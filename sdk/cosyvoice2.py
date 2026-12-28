"""CosyVoice 2 local SDK and command line. Model/framework imports are lazy."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import secrets
import sys
from threading import Lock
import wave

from core.runtime import Runtime, Unsupported
from models.cosyvoice2.adapter import CosyVoice2Adapter, Synthesis, catalog
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.requests import TEXT_LANGUAGES, instruction_prefix
from sdk import Client
from sdk._files import _new_file


def use_npu_base_format(device):
    """Opt a fresh, dedicated Ascend process into base tensor formats."""
    from models.cosyvoice2.engine import use_npu_base_format as configure
    configure(device)


def _with_audio(reader, *args):
    # Keep file errors at the SDK boundary. Tensor and registered-voice input
    # do not need libsndfile, and the feature extractor stays byte-compatible.
    try:
        return reader(*args)
    except RuntimeError as exc:
        if isinstance(exc, getattr(sys.modules.get("soundfile"), "LibsndfileError", ())):
            raise ValueError("unreadable reference audio") from None
        raise


def _seed(value):
    if value is None:
        return secrets.randbits(63)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("seed must be an unsigned 63-bit integer")
    return value


def _pcm(chunks):
    with closing(chunks):
        for chunk in chunks:
            audio = chunk["tts_speech"]
            yield (audio * 32768).round().clamp(-32768, 32767).short().numpy().astype("<i2", copy=False).tobytes()


class CosyVoice2:
    """One resident model, one local registry, independently seeded requests."""
    sample_rate = 24000

    def __init__(self, model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=False, trt_concurrent=1,
                 *, device="cpu", precision="auto", profile="auto", max_batch=1, batch_wait_ms=2.,
                 first_hop=None, flow_steps=10, flow_schedule="cosine", flow_graph_frames=(), trace=None,
                 trusted_frontends=None,
                 w8a8=False, calibration=None, calibration_sha256=None, skip_layers=(),
                 tuning=None, tuning_sha256=None, optimization=None, optimization_sha256=None, trim_leading_ms=0,
                 flow_graph_precision="fp32", flow_batch_size=1, continuous=False, flow_encoder_graph=False,
                 fast_decode=False, hift_graph_frames=(), prefill_graph_lengths=(),
                 lexicon=None, lexicon_sha256=None, flow_prompt_frames=0, npu_prompts=False, duplex_hops=(),
                 duplex_first_hop=None, offline_pipeline=False, expected_id=None):
        if load_jit or load_trt or load_vllm or trt_concurrent != 1:
            raise Unsupported("JIT, TensorRT and vLLM are not native AscendVox profiles")
        if fp16 and precision not in ("auto", "fp16"):
            raise ValueError("conflicting precision flags")
        from models.cosyvoice2.engine import Engine
        from models.cosyvoice2.frontend import Prompt
        from models.cosyvoice2.weights import load_speakers
        from models.cosyvoice2.pronunciation import optional_lexicon

        dictionary = optional_lexicon(lexicon, lexicon_sha256)
        self._lexicon = dictionary
        self.lexicon_sha256 = dictionary.sha256 if dictionary else None
        inv = inspect_model(model_dir, trusted_frontends=trusted_frontends)
        if expected_id is not None and inv.model_id != expected_id:
            raise ValueError("CosyVoice 2 model identity mismatch")
        voices = {}
        if (optimization is None) != (optimization_sha256 is None):
            raise ValueError("provide both optimization and optimization_sha256")
        if optimization is not None and any(x is not None for x in
                                            (tuning, tuning_sha256, calibration, calibration_sha256)):
            raise ValueError("optimization supplies its own plan and calibration")
        if tuning is not None or optimization is not None:
            if (offline_pipeline or flow_encoder_graph or flow_prompt_frames or fast_decode or npu_prompts or continuous or w8a8 or skip_layers
                    or trim_leading_ms or duplex_hops or duplex_first_hop is not None or profile != "auto"
                    or first_hop is not None or flow_steps != 10 or flow_schedule != "cosine"
                    or flow_graph_frames or hift_graph_frames or prefill_graph_lengths
                    or max_batch != 1 or batch_wait_ms != 2. or flow_graph_precision != "fp32"
                    or flow_batch_size != 1):
                raise ValueError("tuning cannot be combined with explicit engine options")
            if optimization is not None:
                from models.cosyvoice2.optimization import load_optimization
                settings, voices, calibration = load_optimization(
                    optimization, inv, sha256=optimization_sha256, device=device,
                    precision="fp16" if fp16 else precision, lexicon_sha256=self.lexicon_sha256)
                calibration_sha256 = settings["calibration_sha256"]
            else:
                from models.cosyvoice2.tuning import load_tuning
                settings = load_tuning(tuning, inv, device=device, precision="fp16" if fp16 else precision,
                                       sha256=tuning_sha256, lexicon_sha256=self.lexicon_sha256)
            profile, max_batch = settings["profile"], settings["max_batch"]
            continuous = settings["continuous"]
            fast_decode = settings["fast_decode"]
            offline_pipeline = settings["offline_pipeline"]
            hift_graph_frames = settings["hift_graph_frames"]
            prefill_graph_lengths = settings["prefill_graph_lengths"]
            flow_encoder_graph = settings["flow_encoder_graph"]
            w8a8, skip_layers = settings["w8a8"], settings["skip_layers"]
            if w8a8:
                if (calibration is None or calibration_sha256 is None and tuning_sha256 is None
                        or calibration_sha256 not in (None, settings["calibration_sha256"])):
                    raise ValueError("selected W8A8 requires the measured calibration and a trusted digest")
                calibration_sha256 = settings["calibration_sha256"]
            elif calibration is not None or calibration_sha256 is not None:
                raise ValueError("selected floating executor does not use calibration")
            first_hop, flow_steps = settings["first_hop"], settings["flow_steps"]
            flow_schedule = settings["flow_schedule"]
            batch_wait_ms, flow_graph_frames = settings["batch_wait_ms"], settings["flow_graph_frames"]
            flow_batch_size, flow_graph_precision = settings["flow_batch_size"], settings["flow_graph_precision"]
        elif tuning_sha256 is not None:
            raise ValueError("tuning_sha256 requires a tuning plan")
        self.inventory, self.model_dir = inv, str(inv.root)
        self._lock, self._closed = Lock(), False
        self._voices = {name: Prompt.from_table(row) for name, row in load_speakers(inv).items()}
        if self._voices.keys() & voices.keys():
            raise ValueError("optimization voice conflicts with a registered name")
        self._voices.update(voices)
        self.model = Engine(inv, device=device, precision="fp16" if fp16 else precision, profile=profile,
                            max_batch=max_batch, batch_wait_ms=batch_wait_ms, flow_steps=flow_steps,
                            flow_schedule=flow_schedule,
                            first_hop=first_hop, flow_graph_frames=flow_graph_frames, trace=trace,
                            w8a8=w8a8, calibration=calibration, calibration_sha256=calibration_sha256,
                            skip_layers=skip_layers, trim_leading_ms=trim_leading_ms,
                            duplex_hops=duplex_hops, duplex_first_hop=duplex_first_hop, offline_pipeline=offline_pipeline,
                            flow_graph_precision=flow_graph_precision, flow_batch_size=flow_batch_size,
                            hift_graph_frames=hift_graph_frames, prefill_graph_lengths=prefill_graph_lengths,
                            continuous=continuous, flow_encoder_graph=flow_encoder_graph, fast_decode=fast_decode,
                            lexicon=dictionary, flow_prompt_frames=flow_prompt_frames, npu_prompts=npu_prompts)
        self.ref = self.model.model
        self.fp16 = self.ref.precision == "fp16"
        self._options = {"profile": profile, "width": max_batch}
        operators = catalog(self.ref.device, self.ref.precision, max_batch, self.model.lm.fused,
                            graph=self.model.profile == "graph", flow_graphs=bool(flow_graph_frames), w8a8=w8a8,
                            flow_graph_precision=flow_graph_precision, flow_batch_size=flow_batch_size,
                            flow_encoder_graph=flow_encoder_graph, fast_decode=fast_decode,
                            hift_graphs=bool(hift_graph_frames), prefill_graphs=bool(prefill_graph_lengths),
                            hift_widths=tuple(sorted({n for n, _ in self.model.hift_graphs})))
        adapter = CosyVoice2Adapter(self.ref, self.model, offline_only=offline_pipeline)
        self.client = Client(Runtime(operators).register(adapter))
        operation = "offline" if offline_pipeline else "online"
        self.plan = self.client.plan(self.ref, operation, Synthesis("", None, "zero_shot", 0), **self._options)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._voices.clear()
        self.model.close()

    def list_available_spks(self):
        with self._lock:
            return list(self._voices)

    def execution_counts(self, *, reset=False):
        """Snapshot actual complete-text batches and acoustic work, excluding request content."""
        return self.model.execution_counts(reset=reset)

    def warmup(self, requests, *, workers=1, timeout=300.):
        """Fully consume bounded representative jobs before admitting traffic.

        Accept the same dictionaries as /v1/tts. No prompt, text or PCM is logged.
        """
        from concurrent.futures import ThreadPoolExecutor
        from itertools import islice
        from time import monotonic
        from core.batching.streams import cancellation
        from models.cosyvoice2.requests import validate_request

        if (type(workers) is not int or not 1 <= workers <= 32
                or type(timeout) not in (int, float) or not 0 < timeout <= 3600):
            raise ValueError("invalid warmup limits")
        jobs = list(islice(requests, 65))
        if not 1 <= len(jobs) <= 64:
            raise ValueError("warmup needs 1..64 requests")
        voices = self.list_available_spks()
        jobs = [validate_request(row, voices, max_chars=1024) for row in jobs]

        def run(job):
            if job["seed"] is None:
                job["seed"] = 0
            frames = 0
            deadline = monotonic() + timeout
            with cancellation(None, deadline), closing(self.synthesize(**job)) as audio:
                for payload in audio:
                    if monotonic() >= deadline:
                        raise TimeoutError("warmup timed out")
                    if not isinstance(payload, bytes) or not payload or len(payload) % 2:
                        raise RuntimeError("invalid warmup audio")
                    frames += len(payload) // 2
            if not frames:
                raise RuntimeError("empty warmup audio")
            return frames

        start = monotonic()
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            samples = sum(pool.map(run, jobs))
        return dict(requests=len(jobs), audio_s=samples / self.sample_rate, wall_s=monotonic() - start)

    def _frontends(self, *, acoustic=True, transient=False):
        # Keep a request-local reference while preprocessing outside the lock.
        with self._lock:
            if self._closed:
                raise RuntimeError("model closed")
            if transient and self.model.request_frontend is not None:
                return self.model.request_frontend, self.model.text
            return (self.model.frontend if acoustic else None), self.model.text

    def preview_text(self, text, *, text_language="auto"):
        """Show the actual target segments for whole-text inference without preparing a voice."""
        from tokenizers.decoders import ByteLevel
        from models.cosyvoice2.limits import SEGMENT_LIMIT

        _, tokenizer = self._frontends(acoustic=False)
        decoder = ByteLevel()
        segments = []
        # Read the very same IDs that will reach Qwen, including lexicon edits
        # and punctuation inserted by the active frontend. Keep control tokens.
        for ids in tokenizer.segments(text, limit=SEGMENT_LIMIT, language=text_language):
            part = decoder.decode([tokenizer.bpe.id_to_token(i) for i in ids])
            segments.append(dict(text=part, tokens=len(ids)))
        return dict(text_language=text_language, lexicon=tokenizer.lexicon is not None, segments=segments)

    def _prompt(self, name, prompt_text, prompt_wav, text_frontend, *, register=False):
        if name:
            with self._lock:
                if self._closed:
                    raise RuntimeError("model closed")
                if name not in self._voices:
                    raise ValueError("unknown voice")
                return self._voices[name]
        from models.cosyvoice2.text import normalize
        # Only per-request audio may use the Ascend frontend. Registration and
        # exported voice packs keep their original, host-extracted features.
        acoustic, tokenizer = self._frontends(transient=not register)
        text = normalize(prompt_text) if text_frontend else prompt_text
        return _with_audio(acoustic.extract, tokenizer.encode(text), prompt_wav)

    def add_zero_shot_spk(self, prompt_text, prompt_wav, zero_shot_spk_id):
        name = zero_shot_spk_id
        if not isinstance(name, str) or not name.strip() or len(name) > 256 or not isinstance(prompt_text, str):
            raise ValueError("invalid voice name or prompt text")
        prompt = self._prompt("", prompt_text, prompt_wav, True, register=True)
        with self._lock:
            if self._closed or name in self._voices:
                raise ValueError("closed model or duplicate voice")
            self._voices[name] = prompt
        return True

    def cache_flow_prompts(self, *voices):
        """Replace the resident streaming prompt set. Return the size in bytes."""
        with self._lock:
            if self._closed or not all(isinstance(key, str) and key in self._voices for key in voices):
                raise ValueError("use registered voices on an open model")
            return self.model.cache_flow_prompts([self._voices[key] for key in dict.fromkeys(voices)])

    def save_spkinfo(self, path=None):
        """Export with exclusive creation. Never overwrite a pinned speaker table."""
        import torch
        with self._lock:
            if self._closed:
                raise RuntimeError("model closed")
            data = {key: value.to_table() for key, value in self._voices.items()}
        with _new_file(path if path is not None else self.inventory.root / "spk2info.pt") as output:
            torch.save(data, output)

    def save_voice_pack(self, path, names=None):
        """Export a chosen snapshot to a new local file. Return its SHA-256."""
        from models.cosyvoice2.voice_pack import pack_path, save_pack
        path = pack_path(self.inventory, path)
        with self._lock:
            if self._closed:
                raise RuntimeError("model closed")
            if names is None:
                voices = self._voices.copy()
            else:
                if (not isinstance(names, (tuple, list)) or not names or len(names) > len(self._voices)
                        or not all(type(n) is str and n in self._voices for n in names)
                        or len(set(names)) != len(names)):
                    raise ValueError("expected a nonempty list of unique, registered voice names")
                voices = {key: self._voices[key] for key in names}
        with _new_file(path) as output:
            return save_pack(self.inventory, voices, output)

    def load_voice_pack(self, path, *, sha256=None):
        """Verify all entries first and publish them together under the registry lock."""
        from models.cosyvoice2.voice_pack import read_pack
        with self._lock:
            if self._closed:
                raise RuntimeError("model closed")
        voices = read_pack(self.inventory, path, sha256=sha256)
        with self._lock:
            if self._closed:
                raise RuntimeError("model closed")
            if self._voices.keys() & voices.keys():
                raise ValueError("voice pack contains an already registered name")
            self._voices.update(voices)
        return len(voices)

    def _infer(self, mode, text, prompt, stream, speed, frontend, seed, instruction=(), source=(), *,
               text_language="auto"):
        if self._closed:
            raise RuntimeError("model closed")
        if type(stream) is not bool or type(frontend) is not bool:
            raise ValueError("expected boolean stream and text_frontend")
        if text_language not in TEXT_LANGUAGES or (text_language != "auto" and not frontend):
            raise ValueError("text_language requires the text frontend")
        if text_language != "auto" and not isinstance(text, str):
            from models.cosyvoice2.stream_text import fragments
            text = fragments(text, text_language)
            if self._lexicon is not None:
                text = self._lexicon.spoken_chunks(text)
        if mode == "zero_shot" and (not prompt.text or not prompt.speech):
            raise ValueError("zero-shot synthesis requires prompt text and audio")
        if mode in ("cross_lingual", "instruct2") and not prompt.speech:
            raise ValueError("a reference recording is required")
        row = Synthesis(text, prompt, mode, _seed(seed), speed, tuple(instruction), frontend, tuple(source), text_language)
        return self.client.run(self.ref, "online" if stream else "offline", row, **self._options)

    def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, zero_shot_spk_id="",
                            stream=False, speed=1.0, text_frontend=True, *, seed=None, text_language="auto"):
        prompt = self._prompt(zero_shot_spk_id, prompt_text, prompt_wav, text_frontend)
        return self._infer("zero_shot", tts_text, prompt, stream, speed, text_frontend, seed, text_language=text_language)

    def inference_cross_lingual(self, tts_text, prompt_wav, zero_shot_spk_id="",
                                stream=False, speed=1.0, text_frontend=True, *, seed=None, text_language="auto"):
        prompt = self._prompt(zero_shot_spk_id, "", prompt_wav, False)
        return self._infer("cross_lingual", tts_text, prompt, stream, speed, text_frontend, seed, text_language=text_language)

    def inference_instruct2(self, tts_text, instruct_text, prompt_wav, zero_shot_spk_id="",
                            stream=False, speed=1.0, text_frontend=True, *, seed=None, text_language="auto"):
        if not isinstance(instruct_text, str) or not instruct_text.strip() or len(instruct_text) > 1024:
            raise ValueError("invalid instruction")
        prompt = self._prompt(zero_shot_spk_id, "", prompt_wav, False)
        _, tokenizer = self._frontends(acoustic=False)
        instruction = tokenizer.encode(instruction_prefix(instruct_text, text_frontend))
        return self._infer("instruct2", tts_text, prompt, stream, speed, text_frontend, seed, instruction,
                           text_language=text_language)

    def inference_sft(self, tts_text, spk_id, stream=False, speed=1.0, text_frontend=True, *, seed=None, text_language="auto"):
        prompt = self._prompt(spk_id, "", None, False)
        if prompt.speech:
            raise ValueError("SFT requires a trained speaker entry, not a zero-shot voice")
        return self._infer("sft", tts_text, prompt, stream, speed, text_frontend, seed, text_language=text_language)

    def inference_vc(self, source_wav, prompt_wav, stream=False, speed=1.0, *, seed=None):
        prompt = self._prompt("", "", prompt_wav, False)
        acoustic, _ = self._frontends(transient=True)
        source = _with_audio(acoustic.source, source_wav)
        return self._infer("vc", "", prompt, stream, speed, False, seed, source=source)

    def synthesize(self, text, *, mode="zero_shot", voice, instruct_text="", stream=False, speed=1., seed=None,
                   text_language="auto", prompt_wav=None, prompt_text="", source_wav=None):
        """Yield PCM16 using a registered voice or a single request's reference."""
        if mode == "vc":
            if (voice or text or instruct_text or prompt_text or text_language != "auto"
                    or source_wav is None or prompt_wav is None):
                raise ValueError("voice conversion needs only source and target audio")
            return _pcm(self.inference_vc(source_wav, prompt_wav, stream=stream, speed=speed, seed=seed))
        if source_wav is not None:
            raise ValueError("unexpected source audio")
        if prompt_wav is not None and (voice or mode == "sft"):
            raise ValueError("use either a registered speaker or a reference")
        if prompt_text and (mode != "zero_shot" or prompt_wav is None):
            raise ValueError("unexpected prompt transcript")
        opts = dict(stream=stream, speed=speed, seed=seed, text_language=text_language)
        if mode != "instruct2" and instruct_text:
            raise ValueError("unexpected instruction")
        if mode == "zero_shot":
            chunks = self.inference_zero_shot(text, prompt_text, prompt_wav, voice, **opts)
        elif mode == "cross_lingual":
            chunks = self.inference_cross_lingual(text, prompt_wav, voice, **opts)
        elif mode == "instruct2":
            chunks = self.inference_instruct2(text, instruct_text, prompt_wav, voice, **opts)
        elif mode == "sft":
            chunks = self.inference_sft(text, voice, **opts)
        else:
            raise Unsupported("unknown synthesis mode")
        return _pcm(chunks)


def AutoModel(model_dir, **kwargs):
    return CosyVoice2(model_dir, **kwargs)


def load_voices(model, path):
    """Trusted operator manifest: only local files below the manifest's directory."""
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("duplicate manifest entry")
        return dict(pairs)
    path = Path(path).resolve(strict=True)
    if path.stat().st_size > 2**20:
        raise ValueError("voice manifest too large")
    manifest = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("empty voice manifest")
    for name, entry in manifest.items():
        if not isinstance(entry, dict) or entry.keys() != {"prompt_wav", "prompt_text"}:
            raise ValueError("invalid voice manifest")
        wav = (path.parent / entry["prompt_wav"]).resolve(strict=True)
        if not wav.is_relative_to(path.parent) or not wav.is_file():
            raise ValueError("voice path outside manifest directory")
        model.add_zero_shot_spk(entry["prompt_text"], wav, name)


def _voice_options(cmd):
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--voices", type=Path, help="local JSON prompt manifest")
    group.add_argument("--voice-pack", type=Path, help="local, model-bound prompt features")
    cmd.add_argument("--voice-pack-sha256", help="independently verified SHA-256 for --voice-pack")
    cmd.add_argument("--lexicon", type=Path, help="local UTF-8 pronunciation map for complete targets and explicit en/zh streams")
    cmd.add_argument("--lexicon-sha256", help="expected SHA-256 of the pronunciation map")


def _load_configured_voices(model, args):
    if args.voice_pack is not None:
        model.load_voice_pack(args.voice_pack, sha256=args.voice_pack_sha256)
    elif args.voices is not None:
        load_voices(model, args.voices)


def _warmup_requests(path):
    from models.cosyvoice2.requests import decode_request
    path = Path(path)
    if not path.is_file():
        raise ValueError("warmup needs a local JSONL file")
    with path.open("rb") as source:
        data = source.read(2**20 + 1)
    if len(data) > 2**20:
        raise ValueError("warmup file too large")
    yield from (decode_request(line) for line in data.splitlines() if line.strip())


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("inspect", "speak", "batch", "serve"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--model-dir", required=True)
        cmd.add_argument("--campplus-sha256")
        cmd.add_argument("--speech-tokenizer-sha256")
        if name == "inspect":
            cmd.add_argument("--analyze", action="store_true")
            continue
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--npu-base-format", action="store_true",
                         help="use base tensor formats in this dedicated NPU process")
        cmd.add_argument("--precision", default="auto", choices=("auto", "fp32", "bf16", "fp16"))
        cmd.add_argument("--profile", default="auto", choices=("auto", "fused", "eager", "graph"))
        _voice_options(cmd)
        cmd.add_argument("--trim-leading-ms", type=int, default=0)
        cmd.add_argument("--tuning", help="local, model-specific tuning plan")
        cmd.add_argument("--tuning-sha256")
        cmd.add_argument("--optimization", type=Path, help="private directory published by cv2_optimize")
        cmd.add_argument("--optimization-sha256", help="independently verified optimization.json SHA-256")
        cmd.add_argument("--w8a8", action="store_true")
        cmd.add_argument("--calibration", help="optional W8A8 activation smoothing file")
        cmd.add_argument("--calibration-sha256")
        cmd.add_argument("--skip-layers", nargs="+", type=int, default=())
        cmd.add_argument("--max-batch", type=int, default=1)
        cmd.add_argument("--continuous", action="store_true", help="admit new requests between graph decode steps")
        cmd.add_argument("--fast-decode", action="store_true", help="experimental fused BF16 graph decode")
        cmd.add_argument("--batch-wait-ms", type=float, default=2.)
        cmd.add_argument("--flow-steps", type=int, default=10)
        cmd.add_argument("--flow-schedule", choices=("cosine", "fitted", "fsu", "fsu-mid", "multistep"), default="cosine")
        cmd.add_argument("--first-hop", type=int)
        cmd.add_argument("--duplex-first-hop", type=int, help="override initial audio hop for live text only")
        cmd.add_argument("--duplex-hops", nargs="+", type=int, default=(),
                         help="extra speech token hops after the initial chunk for live text only")
        cmd.add_argument("--flow-graph-frames", nargs="+", type=int, default=())
        cmd.add_argument("--prefill-graph-lengths", nargs="+", type=int, default=(),
                         help="exact Qwen prefix lengths including prompt and task tokens")
        cmd.add_argument("--hift-graph-frames", nargs="+", type=int, default=(),
                         help="exact HiFT lengths including overlap, e.g. 76 108 208")
        cmd.add_argument("--flow-encoder-graph", action="store_true",
                         help="capture FP32 acoustic encoding with per-row lookahead and lengths")
        cmd.add_argument("--flow-graph-precision", choices=("fp32", "fp16"), default="fp32")
        cmd.add_argument("--flow-batch-size", type=int, choices=(1, 2, 4, 8), default=1)
        if name == "speak":
            cmd.add_argument("--text", required=True)
            cmd.add_argument("--text-language", choices=TEXT_LANGUAGES, default="auto")
            cmd.add_argument("--voice", required=True)
            cmd.add_argument("--mode", default="zero_shot", choices=("zero_shot", "cross_lingual", "instruct2", "sft"))
            cmd.add_argument("--instruct-text", default="")
            cmd.add_argument("--output", required=True)
            cmd.add_argument("--seed", type=int)
            cmd.add_argument("--speed", type=float, default=1.)
            cmd.add_argument("--stream", action="store_true")
        if name == "batch":
            cmd.add_argument("--requests", required=True)
            cmd.add_argument("--output-dir", required=True)
            cmd.add_argument("--workers", type=int, default=1)
            cmd.add_argument("--price-per-hour", type=float)
            cmd.add_argument("--offline-pipeline", action="store_true",
                             help="overlap batched Ascend Flow and HiFT for offline synthesis")
            cmd.add_argument("--reuse-speech-tokens", action="store_true",
                             help="share seeded speaker-independent decoding within this offline order")
            cmd.add_argument("--eos-retries", type=int, choices=range(4), default=0,
                             help="retry an offline row only after missing EOS, using a new seed")
        if name == "serve":
            cmd.add_argument("--flow-prompt-frames", type=int, default=0,
                             help="experimental shared CFM prefix length in mel frames")
            cmd.add_argument("--cache-voice", action="append", default=[],
                             help="registered voice for streaming CFM reuse, repeat per voice")
            cmd.add_argument("--warmup-requests", help="finish a local 1..64 row JSONL before listening")
            cmd.add_argument("--host", default="127.0.0.1")
            cmd.add_argument("--port", type=int, default=8000)
            cmd.add_argument("--token-file")
            cmd.add_argument("--cosyvoice-api", action="store_true",
                             help="enable upstream inference forms including in-memory WAV uploads")
            cmd.add_argument("--npu-prompts", action="store_true",
                             help="use the official speech tokenizer and supported speaker encoder on Ascend for uploaded WAVs")
            cmd.add_argument("--studio", action="store_true", help="enable the static listening page at /studio")
            cmd.add_argument("--concurrency", type=int, default=1)
            cmd.add_argument("--queue-size", type=int, default=8)
            cmd.add_argument("--queue-timeout", type=float, default=30.)
            cmd.add_argument("--timeout", type=float, default=300.)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    trusted = {key: value for key, value in (("campplus.onnx", args.campplus_sha256),
                                             ("speech_tokenizer_v2.onnx", args.speech_tokenizer_sha256)) if value}
    if args.action == "inspect":
        inv = inspect_model(args.model_dir, trusted_frontends=trusted)
        report = inv.summary()
        if args.analyze:
            from models.cosyvoice2.weights import analyze_weights
            report["components"] = analyze_weights(inv)
        print(json.dumps(report, indent=2))
        return 0
    if args.voice_pack_sha256 is not None and args.voice_pack is None:
        raise ValueError("--voice-pack-sha256 requires --voice-pack")
    if args.optimization is not None and (args.voices is not None or args.voice_pack is not None):
        raise ValueError("--optimization supplies its own voice registry")
    if args.action == "serve" and args.npu_prompts and not args.cosyvoice_api:
        raise ValueError("use --npu-prompts with --cosyvoice-api")
    if args.action == "serve" and bool(args.flow_prompt_frames) != bool(args.cache_voice):
        raise ValueError("use --flow-prompt-frames and --cache-voice together")
    if args.npu_base_format:
        use_npu_base_format(args.device)
    with CosyVoice2(args.model_dir, device=args.device, precision=args.precision, profile=args.profile,
                    max_batch=args.max_batch, continuous=args.continuous, batch_wait_ms=args.batch_wait_ms, first_hop=args.first_hop,
                    flow_steps=args.flow_steps, flow_schedule=args.flow_schedule,
                    flow_graph_frames=args.flow_graph_frames, trusted_frontends=trusted,
                    flow_graph_precision=args.flow_graph_precision, flow_batch_size=args.flow_batch_size,
                    hift_graph_frames=args.hift_graph_frames, prefill_graph_lengths=args.prefill_graph_lengths,
                    flow_encoder_graph=args.flow_encoder_graph, fast_decode=args.fast_decode,
                    w8a8=args.w8a8, calibration=args.calibration, calibration_sha256=args.calibration_sha256,
                    skip_layers=args.skip_layers, tuning=args.tuning, tuning_sha256=args.tuning_sha256,
                    optimization=args.optimization, optimization_sha256=args.optimization_sha256,
                    lexicon=args.lexicon, lexicon_sha256=args.lexicon_sha256,
                    flow_prompt_frames=getattr(args, "flow_prompt_frames", 0),
                    npu_prompts=getattr(args, "npu_prompts", False),
                    offline_pipeline=getattr(args, "offline_pipeline", False),
                    trim_leading_ms=args.trim_leading_ms, duplex_hops=args.duplex_hops,
                    duplex_first_hop=args.duplex_first_hop) as model:
        _load_configured_voices(model, args)
        if not model.list_available_spks() and not (args.action == "serve" and args.cosyvoice_api):
            raise ValueError("no speakers, provide --voices or --voice-pack")
        if args.action == "serve":
            from serving.tts import serve
            if args.cache_voice:
                size = model.cache_flow_prompts(*args.cache_voice)
                print(json.dumps(dict(flow_prompt_bytes=size)), flush=True)
            if args.warmup_requests:
                result = model.warmup(_warmup_requests(args.warmup_requests),
                                      workers=min(32, args.concurrency), timeout=args.timeout)
                print(json.dumps(dict(warmup=result)), flush=True)
            serve(model, args.host, args.port, token_file=args.token_file, studio=args.studio, concurrency=args.concurrency,
                  queue_size=args.queue_size, queue_timeout=args.queue_timeout, timeout=args.timeout,
                  cosyvoice_api=args.cosyvoice_api)
        elif args.action == "batch":
            from offline.tts import run_orders
            result = run_orders(model, args.requests, args.output_dir, workers=args.workers,
                                price_per_hour=args.price_per_hour, eos_retries=args.eos_retries,
                                reuse_speech_tokens=args.reuse_speech_tokens)
            print(json.dumps(result))
            return int(bool(result["failed"]))
        else:
            pcm = model.synthesize(args.text, mode=args.mode, voice=args.voice, instruct_text=args.instruct_text,
                                   stream=args.stream, seed=args.seed, speed=args.speed, text_language=args.text_language)
            with closing(pcm), _new_file(args.output) as output, wave.open(output, "wb") as wav:
                wav.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
                for data in pcm:
                    wav.writeframesraw(data)
                frames = wav.getnframes()
                if not frames:
                    raise RuntimeError("no audio frames produced")
            print(json.dumps(dict(sample_rate=model.sample_rate, frames=frames,
                                  profile=model.plan.profile, model_id=model.ref.model_id)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
