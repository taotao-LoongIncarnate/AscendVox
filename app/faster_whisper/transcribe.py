"""Local compatibility subset of the usual faster-whisper call surface.

Decoding uses independently registered Hugging Face Whisper weights, with no
remote loading. This module does not import CTranslate2. Use the live and
offline entry points for the dedicated Ascend throughput profiles.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import os
import sys
from pathlib import Path
import math
import tempfile
import threading
import zlib

from .audio import pcm16, RATE
from model_shape import require
from speech814 import VadOptions, segments, align, on_timeline


class _Record:
    def _asdict(self):
        return asdict(self)


@dataclass(frozen=True)
class Word(_Record):
    start: float
    end: float
    word: str
    probability: float


@dataclass(frozen=True)
class Segment(_Record):
    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: list[int]
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float
    words: list[Word] | None
    temperature: float


@dataclass(frozen=True)
class TranscriptionOptions(_Record):
    beam_size: int
    task: str
    word_timestamps: bool
    condition_on_previous_text: bool
    initial_prompt: str | list[int] | None
    max_new_tokens: int
    chunk_length: float
    without_timestamps: bool
    language: str
    length_penalty: float
    temperatures: tuple[float, ...] = (0.0,)


@dataclass(frozen=True)
class TranscriptionInfo(_Record):
    language: str
    language_probability: float
    duration: float
    duration_after_vad: float
    all_language_probs: list[tuple[str,float]] | None
    transcription_options: TranscriptionOptions
    vad_options: VadOptions | dict | None


def _device(d):
    if d == "auto":
        if sys.platform == "linux":
            from importlib.util import find_spec
            if find_spec("torch_npu") is not None:
                import torch
                import torch_npu
                if torch.npu.is_available():
                    return "910B3"
        return "cpu"
    if d in ("npu", "npu:0", "ascend", "910B3"):
        return "910B3"
    if d == "cpu":
        return d
    raise ValueError("device must be 'cpu', 'auto' or 'npu' for this Ascend build")


def _encode(o, pcm):
    return _encode_many(o,[pcm])


def _encode_many(o, chunks):
    samples = [o.np.frombuffer(p, dtype="<i2").astype(o.np.float32)/32768 for p in chunks]
    features = o.fe(samples, sampling_rate=RATE, return_tensors="pt",
                    padding="max_length", truncation=False)
    states=o.run_encoder(features.input_features.to(device=o.device, dtype=o.dtype))
    require(states.ndim==3 and states.shape[0]==len(chunks),"encoder batch size mismatch")
    return states


def _language(o, hs, codes):
    t = o.torch
    ids = t.tensor([[o.vocab["<|startoftranscript|>"]]], device=o.device, dtype=t.long)
    y = o.model.model.decoder(input_ids=ids, encoder_hidden_states=hs,
                              return_dict=True, use_cache=False)
    logits = o.model.proj_out(y.last_hidden_state[:, -1])[0].float()
    lang_ids = t.tensor([o.vocab["<|" + l + "|>"] for l in codes], device=o.device, dtype=t.long)
    scores = logits.index_select(0, lang_ids).softmax(dim=0).cpu().tolist()
    require(all(map(math.isfinite, scores)), "nonfinite language logits")
    return sorted(zip(codes,scores), key=lambda x: -x[1])


def _beam(o, hs, prompt, width, limit, penalty, suppress, first):
    """Autoregressive search. Scores include the terminal EOS and use actual logits."""
    t = o.torch
    ids = t.tensor([prompt], device=o.device, dtype=t.long)
    permanent = t.tensor(suppress, device=o.device, dtype=t.long)
    initial = t.tensor(first, device=o.device, dtype=t.long)
    suppress_index = o.vocab['<|nospeech|>']
    paths, finished = [([], 0.)], []
    cache = None
    for step in range(limit+1):
        # Each beam is a continuation of the same audio, never of another input.
        hidden = hs.expand(len(paths),-1,-1)
        out = o.model.model.decoder(input_ids=ids, encoder_hidden_states=hidden,
                                     past_key_values=cache, use_cache=True, return_dict=True)
        layer = out.last_hidden_state
        if not step:
            first_logits = o.model.proj_out(layer[:, -4]).float()
            silence = float(first_logits[0].softmax(-1)[suppress_index].item())
        logits = o.model.proj_out(layer[:, -1]).float()
        logits.index_fill_(1, permanent, -math.inf)
        if not step:
            logits.index_fill_(1, initial, -math.inf)
        scores = logits.log_softmax(-1) + logits.new_tensor([x[1] for x in paths])[:,None]
        vocab = scores.shape[-1]
        values, indexes = scores.flatten().topk(min(width*2, scores.numel()))
        values, indexes = values.cpu().tolist(), indexes.cpu().tolist()
        require(math.isfinite(values[0]), "invalid or fully masked decoder scores")
        keep, parents, inputs = [], [], []
        for rank,(value,j) in enumerate(zip(values,indexes)):
            if not math.isfinite(value):
                break
            parent, token = divmod(j, vocab)
            seq = paths[parent][0]
            if token == o.eos:
                if rank < width:
                    finished.append((value / (len(seq)+1)**penalty, seq, value / (len(seq)+1)))
            elif step < limit:
                keep.append((seq+[token], value))
                parents.append(parent)
                inputs.append(token)
            if len(keep)==width:
                break
        if not keep or len(finished)>=width:
            break
        cache = out.past_key_values
        if cache is None:
            raise RuntimeError("Whisper decoder did not return incremental caches")
        if parents != list(range(len(paths))):
            cache.reorder_cache(t.tensor(parents, device=o.device, dtype=t.long))
        paths = keep
        ids = t.tensor(inputs, device=o.device, dtype=t.long).reshape(-1,1)
    if not finished:
        raise RuntimeError("decoder reached the token limit before EOS")
    _, chosen, avg = max(finished, key=lambda row: row[0])
    return chosen, avg, silence


class WhisperModel:
    """Load a registered lv3-* directory or a local merged HF Large-v3 export.

    CPU mode uses a reference model. One owner serializes its own decode calls.
    Use separate processes for independent deployment profiles or version switches.
    """

    def __init__(self, model_size_or_path, device="auto", device_index=0,
                 compute_type="default", cpu_threads=0, num_workers=1,
                 download_root=None, local_files_only=True, *, registry=None,
                 expected_id=None, languages=None, calibration_manifest=None,
                 validation_manifest=None, calibration_profile=None,
                 calibration_sha256=None, run_dir=None):
        from model_registry import register,verify,registration_path,SAFE_ID
        from model_runtime import Binding, sdk_owner, ROOT
        require(device_index in (0,[0]) and num_workers==1, "use a single visible device and one worker")
        require(compute_type in ("float16","default","auto"), "supported compute_type is float16")
        require(type(cpu_threads) is int and 0<=cpu_threads<=256, "invalid cpu_threads")
        require(download_root is None and type(local_files_only) is bool, "only local weights are supported")
        require(__debug__ and sys.version_info >= (3,11), "Python 3.11+ required with checks enabled")
        source = Path(model_size_or_path).expanduser()
        base = Path(registry or os.environ.get("WHISPER_REGISTRY", Path.home()/".cache"/"whisper-ascend"/"models"))
        if not (source/"model.json").is_file() and not SAFE_ID.fullmatch(source.name):
            require(not base.resolve().is_relative_to(ROOT), "keep registry separate from the application")
            source = Path(register(source, base, languages)["root"])
        elif languages is not None:
            raise ValueError("use the language list chosen at registration")
        source=registration_path(source,expected_id)
        card,snap = verify(source,expected_id)
        require(not (validation_manifest and not calibration_manifest), "validation requires calibration input")
        require(not (calibration_manifest and calibration_profile) and
                bool(calibration_profile)==bool(calibration_sha256), "invalid calibration parameters")
        if calibration_manifest and not run_dir:
            raise ValueError("set run_dir for a new, persistent calibration")
        self._scratch = None
        if run_dir is None:
            self._scratch = tempfile.TemporaryDirectory(prefix="asc-sdk-")
            run = Path(self._scratch.name)
        else:
            run = Path(run_dir).resolve()
            require(not run.is_relative_to(ROOT) and not run.is_relative_to(source), "use an external run directory")
            run.mkdir(mode=0o700,parents=True,exist_ok=False)
        self._gate = threading.RLock()
        self._ctx = ctx = Binding(card,snap,run,_device(device),"eager")
        ctx.attention = 'eager'
        ctx.threads = cpu_threads or 4
        ctx.tuning = bool(calibration_manifest or calibration_profile)
        ctx.prepare_inputs()
        ctx.begin(run)
        self._owner = sdk_owner(ctx)
        self._owner.lexical_tokens=frozenset(ctx.spec['lexical_extensions'])
        self._closed = False
        self.model_id, self.device = ctx.key, self._owner.device
        self.model_path = str(source)
        self.hf_tokenizer = self._owner.tok
        self.supported_languages = ctx.plan['languages'][:]
        self.is_multilingual = len(self.supported_languages)>1
        self.calibration = None
        if ctx.tuning:
            from calibration import apply
            self.calibration = apply(ctx,self._owner,
                train=Path(calibration_manifest) if calibration_manifest else None,
                validation=Path(validation_manifest) if validation_manifest else None,
                profile=Path(calibration_profile) if calibration_profile else None, pin=calibration_sha256)

    def __enter__(self):
        require(not self._closed, "model is closed")
        return self

    def __exit__(self,*_):
        self.close()

    def close(self):
        with self._gate:
            self._closed = True
            self._owner = None
            if self._scratch is not None:
                self._scratch.cleanup()
                self._scratch = None

    def _check(self):
        require(not self._closed, "model is closed")
        return self._owner

    def detect_language(self,audio,*,vad_filter=False,vad_parameters=None,language_detection_segments=1):
        data=pcm16(audio)
        spans=segments(data,vad_filter,vad_parameters)
        with self._gate:
            self._check()
            code,prob,rank,_=self._identify(data,spans,language_detection_segments)
            return code,prob,rank

    def _identify(self,data,spans,n):
        require(type(n) is int and n>=1, "invalid language_detection_segments")
        o=self._check()
        if not spans:
            return 'und',0.0,[],None
        acc={k:0.0 for k in self.supported_languages}
        first=None
        with o.torch.inference_mode():
            for j,(start,end) in enumerate(spans[:n]):
                state = _encode(o,data[2*start:2*end])
                if j==0:
                    first = state
                for lang,value in _language(o,state,self.supported_languages):
                    acc[lang]+=value
        rank=sorted(((k,s/min(n,len(spans))) for k,s in acc.items()), key=lambda x:-x[1])
        return *rank[0],rank,first

    def transcribe(self, audio, language=None, task="transcribe", beam_size=5, *, batch_size=1,
                   temperature=0.0, word_timestamps=False, vad_filter=False,
                   vad_parameters=None, condition_on_previous_text=True,
                   initial_prompt=None, chunk_length=None, max_new_tokens=None,
                   length_penalty=1., language_detection_segments=1,
                   without_timestamps=False, suppress_tokens=(-1,), suppress_blank=True,
                   no_speech_threshold=None, log_prob_threshold=-1.0,
                   prepend_punctuations="\"'“¿([{-", append_punctuations="\"'.。,，!！?？:：”)]}、"):
        with self._gate:
            o = self._check()
            require(type(batch_size) is int and 1<=batch_size<=16,"batch_size must be 1..16")
            require(not(batch_size>1 and self.calibration and self.calibration.get("active")),
                    "a tuned single-input FC1 profile requires batch_size=1")
            require(task in ('transcribe','translate'),"unknown task")
            require(language is None or language in self.supported_languages,"unsupported language")
            require(type(beam_size) is int and 1<=beam_size<=16,"beam_size must be 1..16")
            require(temperature in (0,0.,(0.,),[0.]),"only deterministic temperature=0 is supported")
            require(type(length_penalty) in (float,int) and 0<=length_penalty<=4, "invalid length_penalty")
            require(all(type(v) is bool for v in (vad_filter,word_timestamps,condition_on_previous_text,
                                                  suppress_blank,without_timestamps)), "boolean option required")
            if no_speech_threshold is not None:
                require(0<=no_speech_threshold<=1, "no_speech_threshold must be in [0,1]")
            if log_prob_threshold is not None:
                require(math.isfinite(log_prob_threshold), "invalid log_prob_threshold")
            if not vad_filter:
                require(vad_parameters is None, "enable vad_filter for vad_parameters")
            cap=30.0 if chunk_length is None else float(chunk_length)
            require(0<cap<=30, "chunk_length must be in (0,30]")
            limit=256 if max_new_tokens is None else max_new_tokens
            require(type(limit) is int and 1<=limit<=self._ctx.geom.max_target_positions-4,"invalid token budget")
            if suppress_tokens is None:
                suppress_tokens=[]
            extra=list(suppress_tokens)
            require(all(type(k) is int and (k == -1 or (0<=k<len(o.vocab) and k!=o.eos))
                        for k in extra), "invalid suppression token")
            # The model's control/timestamp mask is mandatory even when a user adds a mask.
            mask=set(o.suppress)
            if -1 not in extra:
                mask-=set(o.gen.get('suppress_tokens') or ())
                mask.update(self._ctx.spec.get("special_below_eos",()))
                mask.update(set(range(o.eos+1,len(o.vocab)))-set(self._ctx.spec['lexical_extensions']))
            mask.update(k for k in extra if k>=0)
            first=o.first if suppress_blank else [o.eos]
            context=[]
            if initial_prompt is not None:
                if isinstance(initial_prompt,str):
                    context=o.tok.encode(" "+initial_prompt.strip(),add_special_tokens=False).ids if initial_prompt.strip() else []
                else:
                    context=list(initial_prompt)
                require(all(type(i) is int and (0<=i<o.eos or i in self._ctx.spec['lexical_extensions']) for i in context),
                        "invalid initial_prompt tokens")
            data=pcm16(audio)
            spans=segments(data,vad_filter,vad_parameters,cap)
            if language is None:
                language,prob,rank,initial_hs=self._identify(data,spans,language_detection_segments)
            else:
                prob,rank,initial_hs=1.0,None,None
            opts=TranscriptionOptions(beam_size,task,word_timestamps,condition_on_previous_text,
                    initial_prompt,limit,cap,without_timestamps,language,float(length_penalty))
            info=TranscriptionInfo(language,prob,len(data)/(2*RATE),sum(b-a for a,b in spans)/RATE,
                                   rank,opts,(vad_parameters or VadOptions()) if vad_filter else None)

        def generate():
            prefix_ids=context
            number=0
            block=None
            base=0
            for j,(a,b) in enumerate(spans):
                raw=data[2*a:2*b]
                with self._gate:
                    model=self._check()
                    prompt=self._ctx.spec['prompts'][language][:]
                    if task=='translate':
                        prompt[2]=model.vocab["<|translate|>"]
                    free=self._ctx.geom.max_target_positions-len(prompt)-limit
                    if prefix_ids:
                        require(free>=2, "not enough decoder space for prompt context")
                        prompt=[model.vocab['<|startofprev|>']]+prefix_ids[-min(223,free-1):]+prompt
                    with model.torch.inference_mode():
                        if j==0 and initial_hs is not None:
                            hs=initial_hs
                        else:
                            if block is None or j>=base+len(block):
                                base=j
                                group=[data[2*start:2*end] for start,end in spans[j:j+batch_size]]
                                block=_encode_many(model,group)
                            hs=block[j-base:j-base+1]
                        ids,avg,silence=_beam(model,hs,prompt,beam_size,limit,length_penalty,sorted(mask),first)
                        if no_speech_threshold is not None and silence>no_speech_threshold and (
                                log_prob_threshold is None or avg<=log_prob_threshold):
                            prefix_ids=[]
                            continue
                        text=model.tok.decode(ids,skip_special_tokens=True)
                        if not text.strip():
                            raise RuntimeError("nonempty segment produced no text")
                        prefix_ids=(prefix_ids+ids)[-223:] if condition_on_previous_text else []
                        words=None
                        if word_timestamps:
                            aligned=align(model,raw,language,ids,task=task,encoded=hs,
                                          prepend_punctuations=prepend_punctuations,
                                          append_punctuations=append_punctuations)
                            words=[Word(**x)for x in on_timeline(aligned,a)]
                            require(words and ''.join(w.word for w in words)==text and
                                    words[-1].end<=b/RATE+1e-6,"word alignment incomplete")
                number+=1
                payload=text.strip().encode('utf8')
                start,end=a/RATE,b/RATE
                if words and not without_timestamps:
                    start,end=words[0].start,words[-1].end
                yield Segment(number,a//160,start,end,text,ids,avg,len(payload)/len(zlib.compress(payload)),silence,words,0.)
        return generate(),info


class BatchedInferencePipeline:
    """Batch the encoder for consecutive segments, isolate each segment's beam and KV."""
    def __init__(self, model:WhisperModel):
        require(isinstance(model,WhisperModel), "pass a local WhisperModel instance")
        self.model=model

    def transcribe(self,audio,language=None,task="transcribe",*,batch_size=8,vad_filter=True,
                   condition_on_previous_text=False,**options):
        return self.model.transcribe(audio,language,task,batch_size=batch_size,vad_filter=vad_filter,
                                    condition_on_previous_text=condition_on_previous_text,**options)
