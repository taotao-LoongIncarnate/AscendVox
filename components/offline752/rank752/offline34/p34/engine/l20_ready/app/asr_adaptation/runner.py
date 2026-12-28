"""Pinned NaijaVox-2.0 offline short-utterance inference. No remote code or downloads.

All comparison modes use known-language prompts and full 30-second Whisper
encoder windows. Duration ordering may affect decoder padding; it does not
shorten encoder windows. The timed section processes pre-staged PCM data and
excludes model load, manifest validation, warmup, and writing the result files.
This is a sequential offline microbatch harness, not a streaming service.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

REVISION = "22b94de94e59419cc9d6e25e6eaeceb1f1c42d00"
MODEL = "Axiveri/NaijaVox-2.0"
WEIGHTS_SHA256 = "7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7"
# Original Git blob object IDs from the model repository at REVISION.
BLOBS = {
    "config.json": "7dae54dcf2b7441005ddc35756071e3899b05e9b",
    "generation_config.json": "83c0143653f573939612e8c6e28d68f6e1eca026",
    "preprocessor_config.json": "931c77a740890c46365c7ae0c9d350ba3cca908f",
    "processor_config.json": "22755f693c72f1a96070a4fa82465ca007d5ab91",
    "tokenizer.json": "30aa56235b1e59abfd56522389c9a0b8b219114c",
    "tokenizer_config.json": "539cee294546d951e1f9ab6ba75cdfecb6040bb3",
}
TOKENS = {"<|endoftext|>": 50257, "<|startoftranscript|>": 50258,
          "<|transcribe|>": 50360, "<|notimestamps|>": 50364,
          "<|en|>": 50259, "<|ha|>": 50354, "<|yo|>": 50325,
          "<|ig|>": 51866, "<|pcm|>": 51867}
LANGS = ("en", "ha", "yo", "ig", "pcm")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def asjson(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def blob_oid(b):
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()


def verify_snapshot(root):
    for name, expected in BLOBS.items():
        if blob_oid((root / name).read_bytes()) != expected:
            raise ValueError(f"{name} differs from {MODEL}@{REVISION}")
    if sha(root / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Weight SHA-256 differs from pinned HF revision")
    for ext in ("*.safetensors.index.json", "*.safetensors", "adapter_config.json", "modeling_*.py"):
        if any(p.name != "model.safetensors" for p in root.glob(ext)):
            raise ValueError("Model directory must contain only the pinned checkpoint; found extra " + ext)


def prompt(vocab, lang):
    if lang not in LANGS:
        raise ValueError(f"Expected known language in {LANGS}: {lang!r}")
    for token, expected in TOKENS.items():
        if vocab.get(token) != expected:
            raise ValueError(f"Tokenizer mismatch: {token} requires ID {expected}")
    return [vocab[k] for k in ("<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>")]


@dataclass
class Item:
    id: str
    lang: str
    reference: str
    pcm: bytes
    audio_sha256: str

    @property
    def duration(self):
        return len(self.pcm) / 32000


def read_items(path, limit=None, only_ids=()):
    """Validate all selected files once before the timed section."""
    items, seen = [], set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        uid = j["id"]
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Missing/duplicate/invalid manifest id: {uid!r}")
        seen.add(uid)
        if only_ids and uid not in only_ids or limit is not None and len(items) >= limit:
            continue
        lang = j.get("lang", j.get("language"))
        prompt(TOKENS, lang)
        if not isinstance(j.get("reference"), str):
            raise ValueError(f"{uid}: missing text reference")
        wav = path.parent / j.get("audio", j.get("audio_path", ""))
        digest = sha(wav)
        expected = j.get("sha256", j.get("audio_sha256"))
        if expected and expected.lower() != digest:
            raise ValueError(f"{uid}: audio content differs from manifest")
        with wave.open(str(wav), "rb") as f:
            n = f.getnframes()
            if (f.getframerate(), f.getsampwidth(), f.getnchannels(), f.getcomptype()) != (16000, 2, 1, "NONE"):
                raise ValueError(f"{uid}: requires 16kHz mono PCM16 WAV")
            if not 0 < n <= 480000:
                raise ValueError(f"{uid}: requires 0 < audio length <= 30s; no truncation")
            pcm = f.readframes(n)
        if len(pcm) != 2*n:
            raise ValueError(f"{uid}: truncated WAV")
        items.append(Item(uid, lang, j["reference"], pcm, digest))
    if set(only_ids) - seen:
        raise ValueError(f"Unknown IDs: {set(only_ids)-seen}")
    if not items:
        raise ValueError("No selected audio")
    return items


def batches(items, size, order):
    if size < 1 or order not in {"input", "duration"}:
        raise ValueError("Invalid batching arguments")
    seq = sorted(items, key=lambda x: x.duration) if order == "duration" else list(items)
    return [seq[i:i+size] for i in range(0, len(seq), size)]


def strip_generated(ids, prefix, eos=50257):
    values = list(ids)
    if values[:len(prefix)] != prefix:
        raise ValueError("Generation changed the forced language prompt")
    tail = values[len(prefix):]
    cut = tail.index(eos) if eos in tail else len(tail)
    return tail[:cut], eos in tail


class Engine:
    def __init__(self, root, device, dtype, threads, attention="eager"):
        import numpy as np
        import torch
        import transformers
        from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
        from transformers.generation import GenerationMixin
        from tokenizers import Tokenizer

        self.np, self.torch, self.generate = np, torch, GenerationMixin.generate
        self.device = device
        if device == "npu":
            import torch_npu  # noqa: F401 -- registers NPU ops
        self.acc = getattr(torch, device) if device in {"npu", "cuda"} else None
        if self.acc is not None and not self.acc.is_available():
            raise RuntimeError(f"{device} unavailable, CPU fallback disabled")
        if threads:
            torch.set_num_threads(threads)
        torch.manual_seed(0)
        self.dtype = getattr(torch, dtype)
        self.tokenizer = Tokenizer.from_file(str(root/"tokenizer.json"))
        self.vocab = self.tokenizer.get_vocab()
        for lang in LANGS:
            prompt(self.vocab, lang)
        self.extractor = WhisperFeatureExtractor.from_pretrained(str(root), local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(root), local_files_only=True, use_safetensors=True, torch_dtype=self.dtype,
            attn_implementation=attention).eval().to(device)
        if any(p.device.type != device for p in self.model.parameters()):
            raise RuntimeError("Model parameters not fully on requested device")
        self.sync()
        self.versions = {"torch":str(torch.__version__), "transformers":transformers.__version__,
                         "tokenizers":md.version("tokenizers"), "cpu_threads":torch.get_num_threads(),
                         "python":sys.version.split()[0], "platform":platform.platform(),
                         "device_name":self.acc.get_device_name(0) if self.acc is not None else platform.processor(),
                         "torch_npu":md.version("torch-npu") if device=="npu" else None,
                         "torch_cuda":torch.version.cuda if device=="cuda" else None}

    def sync(self):
        if self.acc is not None:
            self.acc.synchronize()

    def profile_one(self, batch, use_cache, max_tokens, directory):
        """Optional extra, untimed replay for inspecting device kernels/CPU fallbacks."""
        directory.mkdir(parents=True, exist_ok=False)
        if self.device == "npu":
            import torch_npu
            profmod = torch_npu.profiler
            activities = [profmod.ProfilerActivity.CPU, profmod.ProfilerActivity.NPU]
        else:
            profmod = self.torch.profiler
            activities = [profmod.ProfilerActivity.CPU]
            if self.device == "cuda":
                activities.append(profmod.ProfilerActivity.CUDA)
        with profmod.profile(activities=activities, record_shapes=True,
                             on_trace_ready=profmod.tensorboard_trace_handler(str(directory))) as prof:
            self.run_batch(batch, use_cache, max_tokens)
            prof.step()

    def run_batch(self, batch, use_cache, max_tokens):
        torch, np = self.torch, self.np
        t0 = time.perf_counter()
        waves = [np.frombuffer(i.pcm, dtype="<i2").astype(np.float32)/32768.0 for i in batch]
        with torch.inference_mode():
            features = self.extractor(waves, sampling_rate=16000, return_tensors="pt",
                                      return_attention_mask=True, padding="max_length", truncation=False)
            if tuple(features.input_features.shape[1:]) != (128,3000):
                raise ValueError(f"Unexpected Whisper feature shape: {features.input_features.shape}")
            tf = time.perf_counter()
            x = features.input_features.to(self.device, dtype=self.dtype)
            mask = features.attention_mask.to(self.device)
            prefixes = [prompt(self.vocab, i.lang) for i in batch]
            dec = torch.tensor(prefixes, dtype=torch.long, device=self.device)
            self.sync()
            tm = time.perf_counter()
            enc = self.model.get_encoder()(x, return_dict=True)
            self.sync()
            te = time.perf_counter()
            # Short-form, explicit known-language decoder prefix. Use normal
            # seq2seq generation to keep full token sequences including the prompt.
            seq = self.generate(self.model, encoder_outputs=enc, attention_mask=mask,
                                decoder_input_ids=dec, max_new_tokens=max_tokens,
                                use_cache=use_cache, num_beams=1, do_sample=False,
                                return_dict_in_generate=False)
            self.sync()
            td = time.perf_counter()
            raw = seq.cpu().tolist()
        outputs = []
        for ids, pref in zip(raw, prefixes, strict=True):
            ids2, stopped = strip_generated(ids,pref)
            text = self.tokenizer.decode(ids2, skip_special_tokens=True).strip()
            outputs.append({"prediction":text, "text":text, "prompt_ids":pref,
                            "token_ids":ids, "generated_tokens":len(ids2),
                            "stop_reason":"eos" if stopped else "max_new_tokens"})
        end = time.perf_counter()
        times = {"frontend_ms":1000*(tf-t0),"transfer_ms":1000*(tm-tf),
                 "encoder_ms":1000*(te-tm), "decoder_ms":1000*(td-te),
                 "output_ms":1000*(end-td),"batch_wall_ms":1000*(end-t0)}
        return outputs, times


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda","npu"),required=True)
    p.add_argument("--dtype", choices=("float32","float16","bfloat16"))
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--cache", choices=("on","off"), default="on")
    p.add_argument("--attention", choices=("eager","sdpa"), default="eager",
                   help="Change only the attention implementation in an isolated trial")
    p.add_argument("--sort", choices=("input","duration"), default="input")
    p.add_argument("--warmup", type=int, default=1, help="Untimed iterations on first batch")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--cpu-threads", type=int, default=0)
    p.add_argument("--trace-dir",type=Path,help="New directory for a separate untimed first-batch profiler replay")
    p.add_argument("--limit", type=int)
    p.add_argument("--id", dest="ids", action="append", default=[])
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if min(args.cpu_threads, args.warmup)<0 or not 1<=args.max_new_tokens<=444:
        raise ValueError("Nonnegative threads and warmup, 1..444 generated tokens required")
    if args.limit is not None and args.limit<1:
        raise ValueError("--limit must be positive")
    dtype = args.dtype or ("float32" if args.device=="cpu" else "float16")
    items = read_items(args.manifest,args.limit,args.ids)
    bs = batches(items,args.batch_size,args.sort)
    out, meta_path = args.out, Path(str(args.out)+".meta.json")
    if out.exists() or meta_path.exists():
        raise FileExistsError(f"Use a new result name to preserve previous trials: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    verify_snapshot(args.model_dir)
    engine = Engine(args.model_dir,args.device,dtype,args.cpu_threads,args.attention)
    for _ in range(args.warmup):
        engine.run_batch(bs[0],args.cache=="on",args.max_new_tokens)
    if args.trace_dir:
        engine.profile_one(bs[0],args.cache=="on",args.max_new_tokens,args.trace_dir)
    if engine.acc is not None:
        engine.acc.reset_peak_memory_stats()
    records = []
    start = time.perf_counter()
    for idx,batch in enumerate(bs):
        entry = time.perf_counter()
        try:
            preds, times = engine.run_batch(batch,args.cache=="on",args.max_new_tokens)
            status = "ok"
        except Exception as exc:
            try: engine.sync()
            except Exception: pass
            times = {"batch_wall_ms":1000*(time.perf_counter()-entry)}
            preds = [{"prediction":"","text":"","error":type(exc).__name__+": "+str(exc)} for _ in batch]
            status = "error"
        for i,pred in zip(batch,preds,strict=True):
            records.append(dict(id=i.id,lang=i.lang,language=i.lang,reference=i.reference,
                                audio_sha256=i.audio_sha256,audio_seconds=i.duration,
                                status=status,mode="offline",device=args.device,batch_id=idx,
                                latency_s=times["batch_wall_ms"]/1000,**pred,**times))
    elapsed = time.perf_counter()-start
    count = sum(r["status"]=="ok" for r in records)
    peak = int(engine.acc.max_memory_allocated()) if engine.acc is not None else None
    meta = dict(model=MODEL,model_revision=REVISION,weight_sha256=WEIGHTS_SHA256,
                manifest_sha256=sha(args.manifest),ids=[i.id for i in items],
                mode="offline",device=args.device,dtype=dtype,known_language=True,
                cache=args.cache,sort=args.sort,batch_size=args.batch_size,num_beams=1,
                attn_implementation=args.attention,warmup=args.warmup,max_new_tokens=args.max_new_tokens,
                trace_replay_before_measurement=bool(args.trace_dir),
                wall_s=elapsed,wall_seconds=elapsed,ok=count,errors=len(items)-count,
                peak_allocated_bytes=peak,phase_timings="synchronized",versions=engine.versions)
    out.write_text("".join(asjson(r)+"\n" for r in records),encoding="utf-8")
    meta_path.write_text(asjson(meta)+"\n",encoding="utf-8")
    print(asjson(meta))
    return 0 if count==len(items) else 2


if __name__ == "__main__":
    raise SystemExit(main())
