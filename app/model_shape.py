"""One model contract for import, operator selection, graph capture and execution.
The binaries in this release provide exactly one specialized geometry.
"""
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import json, hashlib

def require(test, message):
    if not test:
        raise ValueError(message)

def canonical(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode("utf-8")

def identity(o):
    return hashlib.sha256(canonical(o)).hexdigest()

def digest(path):
    with Path(path).open('rb') as src:
        return hashlib.file_digest(src, "sha256").hexdigest()

def duplicate_guard(pairs):
    result = {}
    for k,v in pairs:
        require(k not in result, "duplicate key in JSON: " + k[:120])
        result[k] = v
    return result

def decode(raw):
    def reject(v):
        raise ValueError("invalid JSON number " + v)
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=duplicate_guard, parse_constant=reject)

def load(path, limit=32<<20):
    p=Path(path)
    require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit, "missing or unsafe file: " + p.name)
    return decode(p.read_bytes())

def emit(p, obj):
    with Path(p).open("xb") as dst:
        dst.write(canonical(obj)+b"\n")

@dataclass(frozen=True)
class Shape:
    d_model: int = 1280
    encoder_layers: int = 32
    decoder_layers: int = 32
    encoder_attention_heads: int = 20
    decoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    decoder_ffn_dim: int = 5120
    num_mel_bins: int = 128
    max_source_positions: int = 1500
    max_target_positions: int = 448

    @classmethod
    def parse(cls, config):
        require(config.get("model_type")=="whisper" and config.get("is_encoder_decoder",True) is True,
                "expect a Whisper encoder-decoder")
        require(config.get("architectures",["WhisperForConditionalGeneration"])==["WhisperForConditionalGeneration"],
                "expected a merged WhisperForConditionalGeneration")
        require(config.get('activation_function','gelu')=='gelu' and config.get('scale_embedding',False) is False,
                "unsupported embedding scaling or activation")
        require(config.get("num_hidden_layers",config.get("encoder_layers")) == config.get("encoder_layers"),
                "num_hidden_layers disagrees with encoder_layers")
        x={f.name:config.get(f.name) for f in fields(cls)}
        for k,v in x.items():
            require(type(v) is int and v==getattr(ABI,k), f"{k}={v!r}, this build requires Large-v3 {getattr(ABI,k)}")
        return cls(**x)

    @property
    def head(self): return self.d_model//self.decoder_attention_heads
    @property
    def enc_head(self): return self.d_model//self.encoder_attention_heads
    @property
    def frames(self): return self.max_source_positions*2
    @property
    def compression(self): return range(KEEP_HEAD, self.encoder_layers-KEEP_TAIL)
    @property
    def quantizable(self): return range(SKIP_FC1_HEAD,self.encoder_layers-SKIP_FC1_TAIL)
    @property
    def steps(self): return min(DECODER_BUDGET,self.max_target_positions-PROMPT)
    @property
    def cache_len(self): return PROMPT+self.steps
    @property
    def ring_elements(self): return self.max_source_positions * self.d_model
    @property
    def kv_planes(self): return 4*self.decoder_layers

    def tensors(self,vocab,tied=True):
        """Derive all parameter names and dimensions, with linear weights in [out,in] order."""
        d=self.d_model
        dims={}
        def pair(k,n,m=None,*,bias=True):
            dims[k+".weight"]=(n,) if m is None else (n,m)
            if bias: dims[k+".bias"]=(n,)
        for side,n,f in [('encoder',self.encoder_layers,self.encoder_ffn_dim),('decoder',self.decoder_layers,self.decoder_ffn_dim)]:
            pre='model.'+side+'.'
            pair(pre+'layer_norm',d)
            if side=='encoder':
                dims[pre+'conv1.weight']=(d,self.num_mel_bins,3)
                dims[pre+'conv2.weight']=(d,d,3)
                dims[pre+'conv1.bias']=dims[pre+'conv2.bias']=(d,)
                pair(pre+'embed_positions',self.max_source_positions,d,bias=False)
            else:
                pair(pre+'embed_positions',self.max_target_positions,d,bias=False)
                pair(pre+'embed_tokens',vocab,d,bias=False)
                if not tied: pair('proj_out',vocab,d,bias=False)
            for i in range(n):
                p=pre+f'layers.{i}.'
                for name in (('self_attn',) if side=='encoder' else ('self_attn','encoder_attn')):
                    for op in ('q','k','v','out'):
                        pair(p+name+'.'+op+'_proj',d,d,bias=op!='k')
                    pair(p+name+'_layer_norm',d)
                pair(p+'fc1',f,d)
                pair(p+'fc2',d,f)
                pair(p+'final_layer_norm',d)
        return dims

    def check_model(self,model,policy,torch,dtype,device):
        """Fail before capturing any graph on a different physical model."""
        require(Shape.parse(model.config.to_dict())==self, "loaded geometry differs from plan")
        require(len(model.model.encoder.layers)==self.encoder_layers and len(model.model.decoder.layers)==self.decoder_layers,
                "layer count changed after loading")
        tied=policy["tied"]
        actual=model.state_dict()
        expected=self.tensors(policy['vocab'], False)
        require(actual.keys()==expected.keys(), "loaded parameter set mismatch")
        for k,dims in expected.items():
            p=actual[k]
            require(tuple(p.shape)==dims and p.dtype==dtype and p.device.type==device,
                    "dtype, device or tensor extent mismatch: "+k)
        require((actual['proj_out.weight'].data_ptr()==actual['model.decoder.embed_tokens.weight'].data_ptr())==tied,
                "projection tie mismatch")
        return len(actual)

    def operator(self,vocab):
        return dict(conv=[self.num_mel_bins,self.d_model,3], mel_frames=self.frames,
                    attention=[self.encoder_attention_heads,self.enc_head],
                    decoder_attention=[self.decoder_attention_heads,self.head],
                    encoder_fc1=[self.d_model,self.encoder_ffn_dim],encoder_fc2=[self.encoder_ffn_dim,self.d_model],
                    decoder_fc1=[self.d_model,self.decoder_ffn_dim],decoder_fc2=[self.decoder_ffn_dim,self.d_model],
                    logits=[self.d_model,vocab], residual_width=self.d_model,
                    encoder_scale=self.enc_head**-0.5, decoder_scale=self.head**-0.5)

# These are the single limits of the audited kernel ABI, not caller-provided shapes.
ABI=Shape()
PROMPT,DECODER_BUDGET=4,256
KEEP_HEAD,KEEP_TAIL=6,4
SKIP_FC1_HEAD,SKIP_FC1_TAIL=1,1
SLOTS=5
DIRECT_EOS=50257
PROFILE_VERSION=1
PLAN_VERSION="large-v3.1"
def execution_plan(record,device="910B3",engine="auto"):
    require(device in ("cpu","910B3") and engine in ("auto","direct","eager"),"unknown execution mode")
    spec=record["spec"]
    geom=Shape.parse(dict(spec["geometry"],model_type="whisper"))
    why=[]
    if device!="910B3": why.append("explicit_cpu_reference")
    if spec["eos"]!=DIRECT_EOS or spec['space']!=220: why.append("native_token_boundary")
    if spec["lexical_extensions"]: why.append("extended_output_alphabet")
    if not spec["tied"]: why.append("untied_projection")
    if spec['vocab'] not in (51866,51868): why.append('not_a_built_head_width')
    if engine=="direct": require(not why,"direct ABI incompatible: "+",".join(why))
    native=engine!="eager" and not why
    slots=SLOTS if native else 1
    scalar="float16"
    plan=dict(version=PLAN_VERSION,model_id=record['model_id'],weights_sha256=record['files']['model.safetensors'],
              device=device,dtype=scalar,engine="direct" if native else "eager",
              selection=why or (["explicit_eager"] if not native else ["supported_kernel_abi"]),
              operators=geom.operator(spec["vocab"]),schema_sha256=record["tensor_schema_sha256"],
              kernels={"encoder":"X20","fc1":"direct692","decoder":"DEXQ"} if native else
                      {"encoder":"torch","fc1":"torch","decoder":"torch"},
              slots=slots, max_tokens=geom.steps, generation="greedy,no_timestamps",
              context={"utterance_frames":geom.frames,"encoder":geom.max_source_positions,
                       "target":geom.max_target_positions,"prompt":PROMPT},
              cache={"self":[geom.decoder_layers,2,1,geom.decoder_attention_heads,geom.cache_len,geom.head],
                     "cross":[geom.decoder_layers,2,1,geom.decoder_attention_heads,geom.max_source_positions,geom.head],
                     "allocation":"slot" if native else "request_dynamic_upper_bound",
                     "sharing":"read_only_parameters_only"},
              graphs={"family":"X20-F-ready" if native else "eager",
                      "incremental_rows":list(range(1,slots+1)) if native else [],
                      "encoder_input":[1,geom.num_mel_bins,geom.frames],
                      "encoder_output":[1,geom.max_source_positions,geom.d_model],
                      "encoder_layers":geom.encoder_layers,"decoder_layers":geom.decoder_layers,
                      "lifetime":"one_process_one_model","disk_replay":False},
              precision={"quantized_layers":[],"calibration":None,"compressed_layers":[],
                         "rank19":False,"stream_revisions":False},
              languages=sorted(spec["prompts"]),prompt_digest=identity(spec["prompts"]),
              masks=identity([spec["suppress"],spec["first"]]))
    if device=='cpu':
        plan["cpu_reference"]="fp16_storage_float32_linear"
    if native:
        from kernel_layout import lower
        plan["tiling"]=lower(geom).proof()
    plan["graph_key"]=identity(plan)
    return plan
