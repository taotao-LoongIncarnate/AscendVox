"""Local compatibility subset of the usual faster-whisper call surface.

Decoding uses independently registered Hugging Face Whisper weights, with no
remote loading. This module does not import CTranslate2. Use the live and
offline entry points for the dedicated Ascend throughput profiles.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict, replace
from itertools import islice
import os
import sys
from pathlib import Path
import math
import tempfile
import threading
import zlib

from audio.decode import detection_prefix, pcm16, pad_or_trim, RATE
from audio.vad import VadOptions, segments, clip_ranges, _options, selected_silero, vad_receipt
from .shape import require
from .alignment import align_parts, attach_words, find_alignment, on_timeline, prompt_for
from .search import TokenLimitError, search as _beam
from .features import FeatureExtractor, MelWindows
from .timestamps import TimestampGrid, TimestampRules
from .tokenizer import Tokenizer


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
    language: str | None = None
    retry_no_repeat_ngram_size: int = 0


@dataclass(frozen=True)
class TranscriptionOptions(_Record):
    beam_size: int
    task: str
    word_timestamps: bool
    condition_on_previous_text: bool
    initial_prompt: str | list[int] | None
    max_new_tokens: int | None
    chunk_length: float
    without_timestamps: bool
    language: str | None
    length_penalty: float
    temperatures: tuple[float, ...] = (0.0,)
    best_of: int = 5
    patience: float = 1.
    repetition_penalty: float = 1.
    no_repeat_ngram_size: int = 0
    compression_ratio_threshold: float | None = 2.4
    log_prob_threshold: float | None = -1.
    no_speech_threshold: float | None = None
    prompt_reset_on_temperature: float = .5
    prefix: str | None = None
    hotwords: str | None = None
    suppress_blank: bool = True
    suppress_tokens: tuple[int, ...] = (-1,)
    multilingual: bool = False
    prepend_punctuations: str = "\"'“¿([{-"
    append_punctuations: str = "\"'.。,，!！?？:：”)]}、"
    clip_timestamps: str | list | None = "0"
    max_initial_timestamp: float = 1.
    timestamp_mode: str = "window"
    repeat_initial_prompt: bool = False
    language_detection_segments: int = 1
    language_detection_threshold: float | None = .5
    hallucination_silence_threshold: float | None = None
    feature_padding: str = "waveform"
    retry_no_repeat_ngram_size: int = 0


@dataclass(frozen=True)
class TranscriptionInfo(_Record):
    language: str | None
    language_probability: float
    duration: float
    duration_after_vad: float
    all_language_probs: list[tuple[str,float]] | None
    transcription_options: TranscriptionOptions
    vad_options: VadOptions | dict | None


def _encode(o, pcm):
    return _encode_many(o,[pcm])


def _encode_many(o, chunks):
    samples = [o.np.frombuffer(p, dtype="<i2").astype(o.np.float32)/32768 for p in chunks]
    features = o.fe(samples, sampling_rate=RATE, return_tensors="pt",
                    padding="max_length", truncation=False)
    states=o.run_encoder(features.input_features.to(device=o.device, dtype=o.dtype))
    require(states.ndim==3 and states.shape[0]==len(chunks),"encoder batch size mismatch")
    return states


def _feature_plan(owner, data, spans, padding, continuous):
    require(padding in ("waveform", "faster_whisper"), "unknown feature_padding")
    if padding == "waveform" or not spans:
        return None
    return MelWindows(owner.fe, data, continuous)


def _encode_spans(owner, data, spans, plan, *, detect=False):
    if plan is None:
        return _encode_many(owner, [data[2*a:2*b] for a, b in spans])
    features = owner.np.stack([plan.row(a, b, detect=detect) for a, b in spans])
    tensor = owner.torch.from_numpy(features).to(device=owner.device, dtype=owner.dtype)
    hidden = owner.run_encoder(tensor)
    require(hidden.ndim == 3 and hidden.shape[0] == len(spans), "encoder batch size mismatch")
    return hidden


def _offset_gap(pcm, a, b):
    """A rectangular DC step can ring at both edges after telephone resampling."""
    edge, frame = 3 * RATE // 1000, RATE // 50  # 3 ms fringe, 20 ms flat guards
    if a < frame + edge or b + frame + edge > len(pcm) or b - a < frame + 2*edge:
        return False
    before, after = pcm[a-edge-frame:a-edge], pcm[b+edge:b+edge+frame]
    middle = pcm[a+edge:b-edge]
    base, level = int(before[0]), int(middle[0])
    if (base == level or before.min() != before.max() or (after != base).any()
            or middle.min() != middle.max()):
        return False

    # Opposite steps through the same linear filter have complementary
    # responses. Check every sample, allowing just a shared halfway rounding
    # on the interpolated sample immediately before an 8 -> 16 kHz boundary.
    step = abs(level - base)
    for i in range(-edge, edge):
        x, y = int(pcm[a+i]), int(pcm[b+i])
        if abs(x - (base if i < 0 else level)) > step or abs(y - (level if i < 0 else base)) > step:
            return False
        residual = x + y - (base + level)
        if residual and not (i == -1 and x == y and abs(residual) == 1):
            return False
    return True


def _word_windows(pcm, spans, minimum, *, continuous=False):
    """Keep original coordinates. Exact DC has no word clock, even with VAD off."""
    kept, breaks = [], set()
    for a, b in spans:
        if b - a < minimum:
            continue
        samples = pcm[a:b]
        if samples.min() == samples.max() or (continuous and _offset_gap(pcm, a, b)):
            if kept:
                breaks.add(len(kept))
        else:
            kept.append((a, b))
    return kept, breaks


def _speech_prefix(pcm, spans, windows):
    """Pack VAD speech for language estimation only, without moving any captions."""
    data = memoryview(pcm)
    limit = windows * 30 * RATE * 2
    prefix = bytearray()
    for a, b in spans:
        prefix.extend(data[2*a:min(2*b, 2*a + limit - len(prefix))])
        if len(prefix) == limit:
            break
    return prefix


def _language_states(owner, data, padding):
    spans = segments(data, False)
    plan = _feature_plan(owner, data, spans, padding, True)
    return (_encode_spans(owner, data, [span], plan, detect=True) for span in spans)


class WhisperDecoder:
    """Load a registration, local Whisper export or standalone file with matching metadata.

    CPU mode uses a reference model. One owner serializes its own decode calls.
    Use separate processes for independent deployment profiles or version switches.
    """

    def __init__(self, model_size_or_path, device="auto", device_index=0,
                 compute_type="default", cpu_threads=0, num_workers=1,
                 download_root=None, local_files_only=True, files=None, revision=None,
                 use_auth_token=None, *, registry=None,
                 expected_id=None, languages=None, calibration_manifest=None,
                 validation_manifest=None, calibration_profile=None,
                 calibration_sha256=None, run_dir=None, metadata_root=None, expected_sha256=None,
                 ct2_tokenizer=None, expected_tokenizer_sha256=None, npu_layout=None):
        from model_registry import register,verify,registration_path,SAFE_ID,metadata_source
        from model_runtime import Binding, sdk_owner, ROOT
        single = type(device_index) is int and device_index == 0
        if type(device_index) is list:
            single = len(device_index) == 1 and type(device_index[0]) is int and device_index[0] == 0
        require(single and type(num_workers) is int and num_workers == 1,
                "use a single visible device and one worker")
        require(compute_type in ("float16","default","auto","float32"), "unsupported compute_type for Whisper")
        if compute_type=="float32":
            require(device in ("cpu","910B3","npu","npu:0","ascend"),
                    "float32 requires explicit device='cpu' or device='npu'")
            require(not any((calibration_manifest,validation_manifest,calibration_profile,calibration_sha256)),
                    "float32 reference does not support INT8 calibration")
        if npu_layout is not None:
            require(npu_layout == "nd" and device in ("910B3","npu","npu:0","ascend")
                    and compute_type != "float32"
                    and not any((calibration_manifest,validation_manifest,calibration_profile,calibration_sha256)),
                    "npu_layout='nd' needs a fresh explicit NPU process without calibration or FP32")
        from device_runtime import resolve_device
        target,self.device_reason=resolve_device(device)
        require(type(cpu_threads) is int and 0<=cpu_threads<=256, "invalid cpu_threads")
        require(type(local_files_only) is bool, "local_files_only must be boolean")
        require(__debug__ and sys.version_info >= (3,11), "Python 3.11+ required with checks enabled")
        require(use_auth_token is None or use_auth_token is False, "do not pass credentials to this loader")
        from .sources import resolve_model
        external = ct2_tokenizer is not None or expected_tokenizer_sha256 is not None
        local_options = metadata_root is not None or expected_sha256 is not None or external
        require(not local_options or files is None, "do not mix local weight options with files=")
        source = resolve_model(model_size_or_path, download_root=download_root, revision=revision,
                               local_files_only=local_files_only or local_options, files=files)
        require(metadata_root is None or metadata_source(source),
                "metadata_root requires a local weight file or classic MLX Whisper directory")
        base = Path(registry or os.environ.get("WHISPER_REGISTRY", Path.home()/".cache"/"whisper-ascend"/"models"))
        if files is not None or (not (source/"model.json").is_file() and not SAFE_ID.fullmatch(source.name)):
            require(not base.resolve().is_relative_to(ROOT), "keep registry separate from the application")
            if files is None:
                source = Path(register(source, base, languages, expected_sha256,
                                       metadata_root=metadata_root, expected_id=expected_id,
                                       ct2_tokenizer=ct2_tokenizer,
                                       expected_tokenizer_sha256=expected_tokenizer_sha256)["root"])
            else:
                from .input_files import model_files
                with model_files(files) as folder:
                    source = Path(register(folder, base, languages, expected_id=expected_id)["root"])
        elif external:
            raise ValueError("CT2 tokenizer options cannot override a registration")
        elif expected_sha256 is not None:
            raise ValueError("use expected_id for a registration, expected_sha256 pins one original weight file")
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
        self.compute_type = "float32" if compute_type=="float32" else "float16"
        self._ctx = ctx = Binding(card,snap,run,target,"eager",compute_type=self.compute_type)
        ctx.attention = 'eager'
        if cpu_threads:
            ctx.threads = cpu_threads
        ctx.tuning = bool(calibration_manifest or calibration_profile)
        ctx.prepare_inputs(sdk=True, npu_layout=npu_layout)
        ctx.begin(run)
        self._owner = sdk_owner(ctx)
        self._owner.lexical_tokens = frozenset(ctx.spec['lexical_extensions'])
        self._owner.special_below_eos = frozenset(ctx.spec.get("special_below_eos", ()))
        self._owner.whisper_prompts = {k: tuple(v) for k, v in ctx.spec['prompts'].items()}
        self.max_length = ctx.geom.max_target_positions
        self.input_stride = 2
        self.num_samples_per_token = TimestampGrid.hop
        self.frames_per_second = RATE // 160
        self.tokens_per_second = RATE // self.num_samples_per_token
        self.time_precision = 1 / self.tokens_per_second
        self._closed = False
        self.model_id, self.device = ctx.key, self._owner.device
        self.model_path = str(source)
        self.hf_tokenizer = self._owner.tok
        self._languages = tuple(ctx.plan['languages'])
        self.is_multilingual = ctx.spec.get('multilingual', True)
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

    @property
    def supported_languages(self):
        return list(self._languages)

    @property
    def feature_extractor(self):
        """Return a local feature utility that cannot change encoder geometry."""
        with self._gate:
            owner = self._check()
            if not hasattr(self, "_extractor"):
                self._extractor = FeatureExtractor.from_registered(owner.fe)
            return self._extractor

    def encode(self, features):
        """Encode complete Mel windows. Return a detached local torch tensor."""
        with self._gate:
            owner = self._check()
            geom = self._ctx.geom
            x = owner.np.asarray(features)
            if x.ndim == 2:
                x = x[None]
            require(x.ndim == 3 and 1 <= len(x) <= 16 and
                    x.shape[1:] == (geom.num_mel_bins, geom.frames) and x.dtype.kind == "f"
                    and owner.np.isfinite(x).all() and owner.np.abs(x).max() <= 65504,
                    "expected finite [batch, mel bins, 3000] features for this model")
            require(not (len(x) > 1 and self.calibration and self.calibration.get("active")),
                    "a tuned single-input FC1 profile requires batch_size=1")
            with owner.torch.inference_mode():
                tensor = owner.torch.tensor(owner.np.ascontiguousarray(x, dtype=owner.np.float32),
                                            device=owner.device, dtype=owner.dtype)
                states = owner.run_encoder(tensor)
                require(tuple(states.shape) == (len(x), geom.max_source_positions, geom.d_model),
                        "encoder output shape mismatch")
                return states.detach()

    def _tokenizer_options(self, owner, tokenizer):
        require(isinstance(tokenizer, Tokenizer) and tokenizer.tokenizer is self.hf_tokenizer
                and tokenizer.multilingual == self.is_multilingual,
                "construct Tokenizer from this model's hf_tokenizer and is_multilingual")
        lang = tokenizer.language_code
        require(lang in self._languages, "unsupported language")
        task = "transcribe"
        if self.is_multilingual:
            require(tokenizer.language == owner.vocab[f"<|{lang}|>"] and
                    tokenizer.task in (owner.vocab["<|translate|>"], owner.vocab["<|transcribe|>"]),
                    "tokenizer task or language mismatch")
            if tokenizer.task == owner.vocab["<|translate|>"]:
                task = "translate"
        else:
            require(tokenizer.task is None and tokenizer.language is None, "unexpected English prompt")
        return lang, task

    def find_alignment(self, tokenizer, text_tokens, encoder_output, num_frames, median_filter_width=7):
        """Align batched text IDs to encoded windows with raw, fixed endpoints.

        num_frames counts valid Mel frames before 30 s padding. This low-level
        method permits zero durations and returns unmerged punctuation groups.
        """
        with self._gate:
            owner = self._check()
            _, task = self._tokenizer_options(owner, tokenizer)
            return find_alignment(owner, tokenizer, task, text_tokens, encoder_output,
                                  num_frames, median_filter_width)

    def add_word_timestamps(self, segments, tokenizer, encoder_output, num_frames,
                            prepend_punctuations, append_punctuations, last_speech_timestamp):
        """Update segment dictionaries in place. One list per encoded window.

        The low-level alignment retains zero-duration groups and may adjust
        the supplied start and end bounds. Return the last speech time.
        """
        with self._gate:
            owner = self._check()
            self._tokenizer_options(owner, tokenizer)
            return attach_words(self, owner, segments, tokenizer, encoder_output, num_frames,
                                prepend_punctuations, append_punctuations, last_speech_timestamp)

    def get_prompt(self, tokenizer, previous_tokens, without_timestamps=False, prefix=None, hotwords=None):
        """Preview the registered prompt with the same validation as transcription."""
        with self._gate:
            owner = self._check()
            lang, task = self._tokenizer_options(owner, tokenizer)
            require(type(without_timestamps) is bool and
                    all(v is None or isinstance(v, str) for v in (prefix, hotwords)),
                    "invalid timestamp flag, prefix or hotwords")
            grid = None if without_timestamps else TimestampGrid(owner)
            history, leading, hints = (_text_tokens(owner, self._ctx.spec, value, label)
                                       for value, label in ((previous_tokens, "previous_tokens"),
                                                             (prefix, "prefix"), (hotwords, "hotwords")))
            return _compose_prompt(owner, lang, task, self.max_length, None, history, leading, hints, grid)

    def detect_language(self, audio=None, features=None, vad_filter=False, vad_parameters=None,
                        language_detection_segments=1, language_detection_threshold=.5, *,
                        feature_padding="waveform"):
        """Detect a language from local audio or a [mel bins, frames] feature matrix."""
        _detection_options(language_detection_segments, language_detection_threshold)
        require(audio is not None or features is not None, "provide audio or features")
        require(type(vad_filter) is bool and (vad_filter or vad_parameters is None),
                "vad_parameters requires vad_filter")
        with self._gate:
            owner = self._check()
            if audio is not None:
                if vad_filter:
                    raw = pcm16(audio)
                    spans = segments(raw, True, vad_parameters)
                    data = _speech_prefix(raw, spans, language_detection_segments)
                else:
                    data = detection_prefix(audio, language_detection_segments)
                states = _language_states(owner, data, feature_padding)
                empty = not data
            else:
                require(not vad_filter, "VAD requires an audio waveform")
                require(feature_padding == "waveform", "feature_padding requires audio")
                feats = owner.np.asarray(features)
                geom = self._ctx.geom
                require(feats.ndim == 2 and feats.shape[0] == geom.num_mel_bins and
                        feats.dtype.kind == "f" and owner.np.isfinite(feats).all(),
                        "expected finite [mel bins, frames] features from this model")
                states = (owner.run_encoder(owner.torch.tensor(
                    owner.np.ascontiguousarray(pad_or_trim(feats[:, i:i + geom.frames], geom.frames))[None],
                    device=owner.device, dtype=owner.dtype
                )) for i in range(0, feats.shape[1], geom.frames))
                empty = not feats.shape[1]
            code, prob, rank, _ = self._identify(states, empty, language_detection_segments,
                                                 language_detection_threshold)
            return code, prob, rank

    def _identify(self, states, empty, n, threshold):
        """Exit on strong evidence. Otherwise use a vote, retaining the winning ranking."""
        if empty:
            return "und", 0., [], None
        if len(self._languages) == 1:
            return self._languages[0], 1., [(self._languages[0], 1.)], None
        owner = self._check()
        votes, best = Counter(), {}
        sums = dict.fromkeys(self._languages, 0.)
        first = None
        with owner.torch.inference_mode():
            for state in islice(states, n):
                if first is None:
                    first = state
                rank = _languages(owner, state, self._languages)[0]
                code, prob = rank[0]
                if threshold is not None and prob > threshold:
                    return code, prob, rank, first
                votes[code] += 1
                if code not in best or prob > best[code][0][1]:
                    best[code] = rank
                for key, score in rank:
                    sums[key] += score
        if threshold is None:
            # Preserve the original equal-window estimator as an explicit option.
            rank = sorted(((k, v / votes.total()) for k, v in sums.items()), key=lambda x: -x[1])
        else:
            rank = best[votes.most_common(1)[0][0]]
        return *rank[0], rank, first

    def _transcribe(self, audio, language=None, task="transcribe", beam_size=5, *,
                    batch_size=1, temperature=0., word_timestamps=False, vad_filter=False,
                    vad_parameters=None, condition_on_previous_text=True, initial_prompt=None,
                    chunk_length=None, max_new_tokens=None, length_penalty=1.,
                    without_timestamps=False, suppress_tokens=(-1,), log_progress=False, **kwargs):
        with self._gate:
            owner = self._check()
            require(type(batch_size) is int and 1 <= batch_size <= 16, "batch_size must be 1..16")
            require(not (batch_size > 1 and self.calibration and self.calibration.get("active")),
                    "a tuned single-input FC1 profile requires batch_size=1")
            require(type(vad_filter) is bool and type(log_progress) is bool, "boolean option required")
            require(vad_filter or vad_parameters is None, "enable vad_filter for vad_parameters")
            require(language is None or language in self._languages, "unsupported language")
            if initial_prompt is not None and not isinstance(initial_prompt, str):
                initial_prompt = list(initial_prompt)
            temps = tuple(temperature) if isinstance(temperature, (tuple, list)) else (temperature,)
            template_size = max(map(len, owner.whisper_prompts.values()))
            maximum = self.max_length - template_size
            opts = TranscriptionOptions(
                beam_size, task, word_timestamps, condition_on_previous_text, initial_prompt, max_new_tokens,
                30. if chunk_length is None else chunk_length, without_timestamps, language, length_penalty,
                temps, suppress_tokens=tuple(suppress_tokens) if suppress_tokens is not None else (),
                **kwargs)
            _validate_options(opts, maximum, self.is_multilingual)
            grid = TimestampGrid(owner) if opts.timestamp_mode == "tokens" else None
            mask, first = _masks(owner, self._ctx.spec, opts, grid)
            initial, prefix, hotwords = (_text_tokens(owner, self._ctx.spec, value, label)
                                         for value, label in ((initial_prompt, "initial_prompt"),
                                                              (opts.prefix, "prefix"), (opts.hotwords, "hotwords")))
            data = pcm16(audio)
            spans = clip_ranges(opts.clip_timestamps, len(data) // 2, opts.chunk_length)
            require(spans is None or not selected_silero(vad_parameters),
                    "explicit clip_timestamps cannot be combined with Silero")
            continuous = spans is None and not vad_filter
            fixed_window = language is not None and continuous
            vad_options = None
            if spans is None:
                if vad_filter:
                    params, _, _ = _options(vad_parameters)
                    # Report the effective finite cap, including in strict JSON receipts.
                    vad_options = replace(params, max_speech_duration_s=min(
                        params.max_speech_duration_s, opts.chunk_length))
                spans = segments(data, vad_filter, vad_options, opts.chunk_length)
            if opts.feature_padding == "faster_whisper":
                # Upstream emits content for complete hops only. Avoid decoding
                # an entirely padded row for a sub-frame tail.
                hop = owner.fe.hop_length
                if continuous:
                    spans = [(a, b) for a, b in spans if b // hop > a // hop]
                else:
                    spans = [(a, b) for a, b in spans if b - a >= hop]
            reported_spans, history_breaks = spans, ()
            if opts.word_timestamps:
                raw = opts.timestamp_mode == "alignment"
                minimum = self.num_samples_per_token if raw else 1
                spans, history_breaks = _word_windows(owner.np.frombuffer(data, dtype="<i2"), spans, minimum,
                                                      continuous=continuous and not raw)
                if raw:
                    # Preserve the existing raw alignment duration and prompt semantics.
                    reported_spans, history_breaks = spans, ()
            plan = _feature_plan(owner, data, spans, opts.feature_padding, continuous)
            if language is None:
                packed = vad_options is not None and len(spans) > 1 and len(self._languages) > 1
                if packed:
                    speech = _speech_prefix(data, spans, opts.language_detection_segments)
                    states = _language_states(owner, speech, opts.feature_padding)
                else:
                    states = (_encode_spans(owner, data, [span], plan, detect=True) for span in spans)
                language, prob, rank, initial_hs = self._identify(
                    states, not spans, opts.language_detection_segments, opts.language_detection_threshold)
                if plan is not None or packed:
                    # Packed speech and the optional guard frame are only
                    # language evidence. Decode each original segment afresh.
                    initial_hs = None
            else:
                prob, rank, initial_hs = 1., None, None
            opts = replace(opts, language=language)
            info = TranscriptionInfo(language, prob, len(data) / (2 * RATE),
                                     sum(b - a for a, b in reported_spans) / RATE, rank, opts, vad_receipt(vad_options))
        rows = self._generate(data, spans, initial_hs, opts, batch_size, mask, first, grid,
                              initial, prefix, hotwords, plan, history_breaks)
        from .scored_decoder import current
        session = current(owner)
        if session is not None and session.kind == "short":
            rows = session.generate(self, rows, data, spans, fixed_window, opts, batch_size,
                                    mask, first, grid, initial, prefix, hotwords)
        if log_progress:
            from tqdm import tqdm
            rows = iter(tqdm(rows, unit="segments"))
        return rows, info

    def _generate(self, data, spans, initial_hs, opts, batch_size, mask, first, grid,
                  initial, prefix, hotwords, plan, history_breaks=()):
        # A model can serve interleaved iterators. Only this generator owns the
        # audio, encoder states, context and result counters for this call.
        cursor = number = 0
        history = initial
        paths = max(opts.best_of if t else opts.beam_size for t in opts.temperatures)
        capacity = 1 if opts.condition_on_previous_text else 16 // paths
        while cursor < len(spans):
            with self._gate:
                owner = self._check()
                with owner.torch.inference_mode():
                    if cursor == 0 and initial_hs is not None:
                        block, initial_hs = initial_hs, None
                    else:
                        block = _encode_spans(owner, data, spans[cursor:cursor+batch_size], plan)
                    langs = [opts.language] * len(block)
                    if opts.multilingual and len(self._languages) > 1:
                        langs = [row[0][0] for row in _languages(owner, block, self._languages)]
            first_in_block = 0
            while first_in_block < len(block):
                with self._gate:
                    owner = self._check()
                    end = min(first_in_block + capacity, len(block))
                    # The first real window still receives the caller's initial prompt.
                    # After a skipped silent window, reset context as for _silent().
                    if cursor in history_breaks:
                        history = []
                    prompts = []
                    for i in range(first_in_block, end):
                        previous = initial if opts.repeat_initial_prompt else history
                        # In independent mode the first prompt may differ in length.
                        if i > first_in_block and not opts.repeat_initial_prompt:
                            previous = []
                        p = _prompt(owner, langs[i], opts, self.max_length, previous,
                                    prefix if cursor == 0 and i == first_in_block else [], hotwords, grid)
                        if prompts and len(p) != len(prompts[0]):
                            break
                        prompts.append(p)
                    size = len(prompts)
                    batch_spans = spans[cursor:cursor+size]
                    states = block[first_in_block:first_in_block+size]
                    # Prompt groups have equal widths. A changed language,
                    # history or prefix can change the available context even
                    # within one encoder block. Keep the public None intact.
                    decode_opts = opts
                    if opts.max_new_tokens is None:
                        decode_opts = replace(opts, max_new_tokens=self.max_length - len(prompts[0]))
                    with owner.torch.inference_mode():
                        results = _decode(owner, states, prompts, decode_opts, mask, first, grid,
                                          [b - a for a, b in batch_spans])
                for j, (result, (a, b)) in enumerate(zip(results, batch_spans, strict=True)):
                    if _silent(result, opts):
                        history = []
                        continue
                    with self._gate:
                        owner = self._check()
                        rows = _parts(owner, states[j:j+1], data[2*a:2*b], a, langs[first_in_block+j],
                                      result, opts, grid, number, model=self)
                    if opts.condition_on_previous_text and result.temperature <= opts.prompt_reset_on_temperature:
                        ids = [k for r in rows for k in r.tokens]
                        history = (history + (grid.text(ids) if grid else ids))[-(self.max_length // 2 - 1):] if rows else []
                    else:
                        history = []
                    del owner  # Suspended iterators must not retain a closed model.
                    for row in rows:
                        with self._gate:
                            self._check()
                        number += 1
                        yield row
                cursor += size
                first_in_block += size


def _languages(owner, hs, codes):
    """Batched first-step posterior normalized over the registered languages."""
    t = owner.torch
    ids = t.full((len(hs), 1), owner.vocab["<|startoftranscript|>"], device=owner.device, dtype=t.long)
    out = owner.model.model.decoder(input_ids=ids, encoder_hidden_states=hs,
                                    return_dict=True, use_cache=False)
    logits = owner.model.proj_out(out.last_hidden_state[:, -1]).float()
    langs = t.tensor([owner.vocab[f"<|{key}|>"] for key in codes], device=owner.device, dtype=t.long)
    scores = logits.index_select(1, langs).softmax(dim=1).cpu().tolist()
    require(all(math.isfinite(p) for row in scores for p in row), "nonfinite language logits")
    return [sorted(zip(codes, row, strict=True), key=lambda x: -x[1]) for row in scores]


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _detection_options(count, threshold):
    require(type(count) is int and count >= 1, "invalid language_detection_segments")
    require(threshold is None or _finite(threshold) and 0 <= threshold <= 1,
            "language_detection_threshold must be in [0,1] or None")


def _validate_options(o, maximum, multilingual):
    _detection_options(o.language_detection_segments, o.language_detection_threshold)
    require(o.task in ("transcribe", "translate"), "unknown task")
    require(multilingual or (o.task == "transcribe" and not o.multilingual),
            "English-only models require English transcription")
    require(type(o.beam_size) is int and 1 <= o.beam_size <= 16, "beam_size must be 1..16")
    require(type(o.best_of) is int and 1 <= o.best_of <= 16, "best_of must be 1..16")
    require(o.temperatures and all(_finite(x) and x >= 0 for x in o.temperatures), "invalid temperature")
    require(_finite(o.patience) and o.patience > 0, "invalid patience")
    require(_finite(o.length_penalty) and 0 <= o.length_penalty <= 4, "invalid length_penalty")
    require(_finite(o.repetition_penalty) and o.repetition_penalty > 0, "invalid repetition_penalty")
    require(type(o.no_repeat_ngram_size) is int and o.no_repeat_ngram_size >= 0, "invalid no_repeat_ngram_size")
    size = o.retry_no_repeat_ngram_size
    require(type(size) is int and 0 <= size <= 256, "invalid retry_no_repeat_ngram_size")
    require(not size or (o.beam_size == 1 and tuple(o.temperatures) == (0.,)
                         and not o.no_repeat_ngram_size and o.timestamp_mode == "window"),
            "token-limit retry requires greedy window mode without an existing n-gram ban")
    require(_finite(o.prompt_reset_on_temperature) and o.prompt_reset_on_temperature >= 0,
            "invalid prompt_reset_on_temperature")
    require(all(type(v) is bool for v in (o.word_timestamps, o.condition_on_previous_text,
                o.suppress_blank, o.without_timestamps, o.multilingual, o.repeat_initial_prompt)),
            "boolean option required")
    require(not (o.repeat_initial_prompt and o.condition_on_previous_text),
            "repeat_initial_prompt requires independent windows")
    require(all(x is None or isinstance(x, str) for x in (o.prefix, o.hotwords)), "invalid prefix or hotwords")
    require(all(isinstance(x, str) for x in (o.prepend_punctuations, o.append_punctuations)),
            "punctuation options must be strings")
    require(o.no_speech_threshold is None or _finite(o.no_speech_threshold) and 0 <= o.no_speech_threshold <= 1,
            "no_speech_threshold must be in [0,1]")
    require(o.log_prob_threshold is None or _finite(o.log_prob_threshold), "invalid log_prob_threshold")
    require(o.compression_ratio_threshold is None or _finite(o.compression_ratio_threshold)
            and o.compression_ratio_threshold > 0, "invalid compression_ratio_threshold")
    require(_finite(o.chunk_length) and 1 / RATE <= o.chunk_length <= 30, "invalid chunk_length")
    require(o.timestamp_mode in ("window", "tokens", "alignment"), "unknown timestamp_mode")
    require(o.timestamp_mode != "alignment" or o.word_timestamps,
            "timestamp_mode='alignment' requires word_timestamps=True")
    maximum += int(o.timestamp_mode == "tokens")  # The no-timestamps token is removed.
    limit = maximum if o.max_new_tokens is None else o.max_new_tokens
    require(type(limit) is int and 1 <= limit <= maximum, "invalid token budget")
    require(o.timestamp_mode != "tokens" or (not o.without_timestamps and limit >= 3),
            "token timestamps require without_timestamps=False and room for a timestamp pair and text")
    require(_finite(o.max_initial_timestamp) and 0 <= o.max_initial_timestamp <= 30,
            "invalid max_initial_timestamp")
    require(o.timestamp_mode == "tokens" or o.max_initial_timestamp == 1.,
            "set timestamp_mode='tokens' for a max_initial_timestamp constraint")
    require(o.hallucination_silence_threshold is None or o.word_timestamps
            and _finite(o.hallucination_silence_threshold) and o.hallucination_silence_threshold > 0,
            "hallucination_silence_threshold requires word_timestamps and a positive duration")


def _masks(owner, spec, opts, grid):
    require(all(type(k) is int and (k == -1 or (0 <= k < len(owner.vocab) and k != owner.eos))
                for k in opts.suppress_tokens), "invalid suppression token")
    extra = set(opts.suppress_tokens)
    mask = set(owner.suppress)
    if -1 not in extra:
        mask -= set(owner.gen.get("suppress_tokens") or ())
        mask.update(spec.get("special_below_eos", ()))
        mask.update(set(range(owner.eos + 1, len(owner.vocab))) - owner.lexical_tokens)
    if grid:
        mask.difference_update(grid.ids)
        if -1 in extra:
            mask.update(owner.gen.get("suppress_tokens") or ())
    mask.update(k for k in extra if k >= 0)
    first = owner.first if opts.suppress_blank else [owner.eos]
    return sorted(mask), first


def _text_tokens(owner, spec, value, label):
    if value is None:
        return []
    if isinstance(value, str):
        ids = owner.tok.encode(" " + value.strip(), add_special_tokens=False).ids if value.strip() else []
    else:
        ids = list(value)
    excluded = set(spec.get("special_below_eos", ()))
    require(all(type(i) is int and (0 <= i < owner.eos or i in owner.lexical_tokens)
                and i not in excluded for i in ids), f"invalid {label} tokens")
    return ids


def _prompt(owner, language, opts, maximum, history, prefix, hotwords, grid):
    return _compose_prompt(owner, language, opts.task, maximum, opts.max_new_tokens,
                           history, prefix, hotwords, grid)


def _compose_prompt(owner, language, task, maximum, limit, history, prefix, hotwords, grid):
    prompt = prompt_for(owner, language, task)
    if grid:
        require(prompt[-1] == owner.vocab["<|notimestamps|>"], "unexpected prompt end")
        prompt.pop()
    reserve = limit if limit is not None else (3 if grid else 1)
    budget = maximum - len(prompt) - reserve
    require(budget >= 0, "not enough decoder space for the model prompt")
    half = maximum // 2 - 1
    if prefix:
        # Upstream limits the lexical prefix before adding the timestamp.
        prefix = prefix[:half]
        if grid:
            prefix = [grid.ids[0], *prefix]
        require(len(prefix) <= budget, "prefix too long for decoder")
        prompt.extend(prefix)
        budget -= len(prefix)
        hotwords = []
    if history or hotwords:
        require(budget >= 2, "not enough decoder space for prompt context")
        hints = hotwords[:min(half, budget - 1)]
        room = min(half, budget - 1 - len(hints))
        tail = history[-room:] if room else []
        prompt = [owner.vocab["<|startofprev|>"], *hints, *tail, *prompt]
    return prompt


def get_compression_ratio(text):
    payload = text.encode("utf8")
    return len(payload) / len(zlib.compress(payload))


def _silent(result, opts):
    return (opts.no_speech_threshold is not None and result.no_speech_prob > opts.no_speech_threshold
            and (opts.log_prob_threshold is None or result.avg_logprob <= opts.log_prob_threshold))


def _decode(owner, states, prompts, opts, mask, first, grid, samples):
    """Retry only weak rows. Every accepted candidate must have reached EOS."""
    pending = list(range(len(prompts)))
    selected = [None] * len(prompts)
    best = [None] * len(prompts)
    for temperature in opts.temperatures:
        inputs = states if len(pending) == len(prompts) else states[pending]
        rules = None
        if grid:
            prefixed = [grid.ids[0] in prompts[j] for j in pending]
            rules = TimestampRules(owner, grid, [samples[j] for j in pending],
                                   opts.max_initial_timestamp, prefixed)
        output = _beam(owner, inputs, [prompts[j] for j in pending], opts, mask, first, temperature,
                       rules, len(opts.temperatures) > 1 or bool(opts.retry_no_repeat_ngram_size))
        if opts.retry_no_repeat_ngram_size:
            # Only absent EOS qualifies. Low probabilities and genuine repeated
            # speech are left untouched when the normal search completed.
            missing = [i for i, value in enumerate(output) if value is None]
            if missing:
                require(grid is None and temperature == 0. and len(opts.temperatures) == 1
                        and opts.beam_size == 1 and not opts.no_repeat_ngram_size, "invalid token-limit retry")
                size = opts.retry_no_repeat_ngram_size
                guarded = replace(opts, no_repeat_ngram_size=size, retry_no_repeat_ngram_size=0)
                subset = inputs if len(missing) == len(pending) else inputs[missing]
                recovered = _beam(owner, subset, [prompts[pending[i]] for i in missing],
                                  guarded, mask, first, temperature, None, True)
                for i, item in zip(missing, recovered, strict=True):
                    if item is not None:
                        output[i] = replace(item, retry_no_repeat_ngram_size=size)
        retry = []
        for i, (j, result) in enumerate(zip(pending, output, strict=True)):
            if result is None:
                retry.append(j)
                continue
            if rules is not None and rules.prefixed[i]:
                # Preserve the supplied starting boundary, never echo the
                # lexical prefix or count it as a generated word.
                result = replace(result, tokens=[grid.ids[0], *result.tokens])
            # Upstream's early exit for silence is stricter than the
            # final skip. A failed compression check must still retry
            # when logprob filtering is off or the threshold is met.
            if (opts.log_prob_threshold is not None and result.avg_logprob < opts.log_prob_threshold
                    and _silent(result, opts)):
                selected[j] = result
                continue
            ids = grid.text(result.tokens) if grid else result.tokens
            text = owner.tok.decode(ids, skip_special_tokens=True).strip()
            complete = bool(text)
            good_ratio = (opts.compression_ratio_threshold is None or
                          get_compression_ratio(text) <= opts.compression_ratio_threshold)
            confident = opts.log_prob_threshold is None or result.avg_logprob >= opts.log_prob_threshold
            score = (complete, good_ratio, result.avg_logprob)
            if best[j] is None or score > best[j]:
                best[j], selected[j] = score, result
            if complete and good_ratio and confident:
                selected[j] = result
            else:
                retry.append(j)
        pending = retry
        if not pending:
            break
    # A failed search can keep the tokens of an earlier attempt. Use
    # the last attempted temperature for prompt reset in the next window.
    for j in pending:
        if selected[j] is None:
            raise TokenLimitError(f"decoder row {j} reached the token limit before EOS at every temperature")
        selected[j] = replace(selected[j], temperature=temperature)
    return selected


def _isolated_anomaly(words, start, end, threshold):
    """Optional conservative guard for isolated, weak attention alignments."""
    if threshold is None:
        return False
    if min(words[0].start - start, end - words[-1].end) < threshold:
        return False
    candidates = [w for w in words if any(c.isalnum() for c in w.word)][:8]
    return bool(candidates) and all(w.probability < .15 or w.end - w.start < .04 for w in candidates)


def _parts(owner, state, raw, offset, language, result, opts, grid, number, *, model=None):
    count = len(raw) // 2
    parts = (list(grid.split(result.tokens, count)) if grid else
             [(0, count, result.tokens, result.tokens)])
    if opts.timestamp_mode == "alignment":
        # Use the existing raw API on this encoder state. Its closed DTW
        # path, terminal query and punctuation rules can leave unassigned
        # speech after an early EOS. Shift the local clock only once below.
        section = dict(start=0., end=count/RATE, tokens=result.tokens, seek=0)
        tokenizer = Tokenizer(owner.tok, model.is_multilingual, opts.task, language)
        model.add_word_timestamps([[section]], tokenizer, state, count // owner.fe.hop_length,
                                  opts.prepend_punctuations, opts.append_punctuations, 0.)
        path = section["words"]
        require(all(w["start"] <= w["end"] for w in path)
                and all(a["end"] <= b["start"] for a, b in zip(path, path[1:])),
                "non-monotonic raw word timing")
        aligned = [path]
    elif opts.word_timestamps:
        aligned = align_parts(owner, raw, language, [((a, b), ids) for a, b, ids, _ in parts],
                              task=opts.task, encoded=state, prepend_punctuations=opts.prepend_punctuations,
                              append_punctuations=opts.append_punctuations, lexical_ends=grid is not None)
    rows = []
    for index, (a, b, ids, tokens) in enumerate(parts):
        text = owner.tok.decode(ids, skip_special_tokens=True)
        if not text.strip():
            raise RuntimeError("nonempty segment produced no text")
        start, end = (offset + a) / RATE, (offset + b) / RATE
        words = None
        if opts.word_timestamps:
            words = [Word(**x) for x in on_timeline(aligned[index], offset)]
            require(words and "".join(w.word for w in words) == text and words[0].start >= start - 1e-6
                    and words[-1].end <= end + 1e-6, "word alignment incomplete")
            if _isolated_anomaly(words, start, end, opts.hallucination_silence_threshold):
                continue
            if not opts.without_timestamps:
                start, end = words[0].start, words[-1].end
        rows.append(Segment(number + len(rows) + 1, offset // 160, start, end, text, tokens,
                            result.avg_logprob, get_compression_ratio(text.strip()), result.no_speech_prob,
                            words, result.temperature, language, result.retry_no_repeat_ngram_size))
    return rows
