"""Offline 16 kHz mono PCM16LE segmentation and Whisper word alignment.

segments() returns disjoint half-open ORIGINAL sample intervals. Keep one PCM
slice per interval. align() operates on one such slice. on_timeline() converts
the relative word times back to the recording clock, including skipped silence.
No weights, runtime downloads or application state are stored by this module.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from numbers import Integral, Real

import numpy as np

__all__ = ["VadOptions", "segments", "align", "on_timeline"]
_RATE = 16000
_WINDOW = 30 * _RATE


def _samples(pcm):
    if not isinstance(pcm, (bytes, bytearray, memoryview)):
        raise TypeError("expected mono PCM16LE bytes")
    view = memoryview(pcm)
    if not view.c_contiguous or view.nbytes % 2:
        raise ValueError("incomplete or non-contiguous PCM16LE")
    return np.frombuffer(view, dtype="<i2")


def _number(value, name, *, infinite=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or value < 0
            or not (math.isfinite(value) or (infinite and value == math.inf))):
        raise ValueError(f"invalid {name}")
    return float(value)


@dataclass(frozen=True)
class VadOptions:
    """Thresholds apply to this module's acoustic score, not a neural posterior."""
    threshold: float = 0.5
    neg_threshold: float | None = None
    min_speech_duration_ms: int = 0
    max_speech_duration_s: float = math.inf
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400
    min_silence_at_max_speech: int = 98
    use_max_poss_sil_at_max_speech: bool = True
    window_size_samples: int = 512


def _options(values):
    if values is None:
        opts = VadOptions()
    elif isinstance(values, VadOptions):
        opts = values
    else:
        if isinstance(values, Mapping):
            args = dict(values)
        elif is_dataclass(values) and not isinstance(values, type):
            args = asdict(values)
        elif hasattr(values, "_asdict"):
            args = values._asdict()
        else:
            raise TypeError("vad_parameters must be a mapping or VAD options")
        alias = "min_silence_at_max_speech_ms"
        if alias in args:
            if "min_silence_at_max_speech" in args:
                raise ValueError("ambiguous minimum silence at forced cut")
            args["min_silence_at_max_speech"] = args.pop(alias)
        if set(args) - {f.name for f in fields(VadOptions)}:
            raise ValueError("unknown vad_parameters field")
        opts = VadOptions(**args)
    high = _number(opts.threshold, "threshold")
    low = (min(high, max(0.01, high - 0.15)) if opts.neg_threshold is None
           else _number(opts.neg_threshold, "neg_threshold"))
    if not 0 < high <= 1 or low > high:
        raise ValueError("expected 0 <= neg_threshold <= threshold <= 1 and threshold > 0")
    for name in ("min_speech_duration_ms", "min_silence_duration_ms",
                 "speech_pad_ms", "min_silence_at_max_speech"):
        _number(getattr(opts, name), name)
    if not _number(opts.max_speech_duration_s, "max_speech_duration_s", infinite=True):
        raise ValueError("max_speech_duration_s must be positive")
    if type(opts.use_max_poss_sil_at_max_speech) is not bool:
        raise ValueError("invalid silence selection flag")
    w = opts.window_size_samples
    if not isinstance(w, Integral) or isinstance(w, bool) or not 160 <= w <= 2048:
        raise ValueError("window_size_samples must be an integer in [160, 2048]")
    return opts, high, low


def _activity(pcm, window):
    """Per-frame evidence from AC level, spectrum and local noise contrast.

    Keep PCM in ADC units. No gain change, filtering or rounding is applied to
    the user's samples. Bound FFT temporaries even for long recordings.
    """
    count = (len(pcm) + window - 1) // window
    rms = np.zeros(count, dtype=np.float32)
    quality = np.zeros_like(rms)
    taper = np.hanning(window).astype(np.float32)
    freq = np.fft.rfftfreq(window, 1 / _RATE)
    speech = (freq >= 100) & (freq <= 4200)
    for offset in range(0, count, 256):
        end = min(offset + 256, count)
        data = pcm[offset * window:end * window]
        if len(data) % window:
            data = np.pad(data, (0, -len(data) % window), mode="edge")
        x = data.reshape(-1, window).astype(np.float32)
        x -= x.mean(axis=1, keepdims=True)
        # Ignore DC plateaux and individual discontinuities including clicks.
        moving = np.count_nonzero(np.diff(x, axis=1), axis=1) >= max(5, window // 64)
        rms[offset:end] = np.sqrt(np.mean(x*x, axis=1)) * moving
        power = np.abs(np.fft.rfft(x * taper, axis=1)) ** 2
        band = power[:, speech]
        share = band.sum(axis=1) / (power.sum(axis=1) + 1e-9)
        band = band + 1e-9
        flatness = np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)
        # White noise is flat, DC, hum and high frequency interference have
        # little energy in the speech band. Weak but voiced frames may survive.
        concentration = np.clip((share - 0.46) / 0.44, 0, 1)
        shape = np.clip((0.54 - flatness) / 0.47, 0, 1)
        quality[offset:end] = (0.55 * shape + 0.45 * concentration) * np.clip(share / 0.36, 0, 1)
    # A local floor provides positive evidence for onsets, never a global
    # loudness cutoff that could remove the quiet speaker in a later turn.
    hop = max(1, round(2 * _RATE / window))
    centers = np.arange(0, count + hop, hop)
    floor = np.array([np.percentile(rms[max(0, k-hop):min(count, k+hop)], 15)
                      for k in centers])
    noise = np.interp(np.arange(count), centers, floor)
    boost = np.clip((rms / np.maximum(1.0, noise) - 1) * 0.5, 0, 1)
    # Quantised speech can retain harmonics below one ADC count RMS.
    # Give that spectral evidence room without amplifying the input.
    level = np.clip((rms - 0.15) / 0.9, 0, 1)
    return np.clip(level * (0.085 + 0.78 * quality + 0.15 * boost), 0, 1)


def _islands(scores, size, hop, high, low):
    # Entry and exit use different thresholds. Exact silence always exits.
    start = None
    for i, score in enumerate(scores):
        if start is None:
            if score >= high:
                start = i * hop
        elif score == 0 or score < low:
            yield start, i * hop
            start = None
    if start is not None:
        yield start, size


def _ranges(islands, size, cap, opts):
    """Combine nearby evidence, distribute padding, then split long turns."""
    ms = _RATE // 1000
    gap = opts.min_silence_duration_ms * ms
    minimum = opts.min_speech_duration_ms * ms
    pad = int(opts.speech_pad_ms * ms)
    # Silence spanning a whole window must be skipped even when the caller
    # requested a window shorter than the usual minimum pause for a cut.
    cut_gap = min(cap, opts.min_silence_at_max_speech * ms)
    turns = []
    for left, right in islands:
        if not turns or left - turns[-1][1] >= gap:
            turns.append([left, right, []])
        else:
            prev = turns[-1]
            if left - prev[1] >= cut_gap:
                prev[2].append((prev[1], left))
            prev[1] = right
    turns = [t for t in turns if t[1] - t[0] >= minimum]
    for i, (left, right, pauses) in enumerate(turns):
        # Never double-count silence in overlapping margins.
        lower = (turns[i-1][1] + left) // 2 if i else 0
        upper = (right + turns[i+1][0]) // 2 if i + 1 < len(turns) else size
        # Fit padding to a short turn rather than creating a silence-only tail.
        room = cap - (right-left)
        if room >= 0:
            before = min(pad, left-lower, room // 2)
            after = min(pad, upper-right, room-before)
            before = min(pad, left-lower, room-after)
        else:
            before = min(pad, left-lower, cap // 4)
            after = min(pad, upper-right, cap // 4)
        pos = left - before
        p = 0
        while right - pos > cap:
            limit = pos + cap
            best = None
            while p < len(pauses) and pauses[p][0] <= limit:
                a, b = pauses[p]
                p += 1
                if a <= pos:
                    continue
                if (best is None or not opts.use_max_poss_sil_at_max_speech
                        or b - a >= best[1] - best[0]):
                    best = a, b
            if best is None:
                stop = resume = limit
            else:
                a, b = best
                stop = min(limit, a+pad, (a+b)//2)
                # Large margins and tiny chunk limits must not create chunks
                # entirely inside the preceding silence.
                resume = max(stop, b-min(pad, cap//4))
                # Only consume gaps before the selected cut. Later ones are
                # candidates for the next window too.
                while p and pauses[p-1][0] > a:
                    p -= 1
            yield pos, stop
            pos = resume
        if pos < right:
            yield pos, min(right+after, pos+cap)


def segments(pcm16: bytes, vad_filter=True, vad_parameters=None, max_seconds=30):
    """Return original [start, end) SAMPLE pairs, each at most 30 seconds.

    vad_filter=False retains the entire input, including digital silence.
    Enabled VAD trims quiet gaps, pads on the original clock and prefers pauses
    to hard cuts at the maximum. No time compression or audio concatenation.
    """
    x = _samples(pcm16)
    if type(vad_filter) is not bool:
        raise TypeError("vad_filter must be boolean")
    duration = min(30.0, _number(max_seconds, "max_seconds", infinite=True))
    if vad_filter:
        opts, high, low = _options(vad_parameters)
        duration = min(duration, opts.max_speech_duration_s)
    cap = int(duration * _RATE)
    if cap <= 0:
        raise ValueError("maximum duration shorter than one sample")
    if not len(x):
        return []
    if not vad_filter:
        return [(a, min(a + cap, len(x))) for a in range(0, len(x), cap)]
    if x.min() == x.max():
        return []
    hop = int(opts.window_size_samples)
    evidence = _activity(x, hop)
    return list(_ranges(_islands(evidence, len(x), hop, high, low), len(x), cap, opts))


def _head_map(owner, heads):
    """Resolve alignment heads locally, with a model-independent fallback."""
    model = owner.model
    layers = model.config.decoder_layers
    width = model.config.decoder_attention_heads
    if heads is None:
        for cfg in (getattr(owner, "gen", None), getattr(model, "generation_config", None), model.config):
            if cfg is None:
                continue
            heads = (cfg.get("alignment_heads") if isinstance(cfg, Mapping)
                     else getattr(cfg, "alignment_heads", None))
            if heads is not None:
                break
    if heads is None:
        return {i: list(range(width)) for i in range(layers // 2, layers)}
    selected = {}
    for layer, head in heads:
        if any(not isinstance(k, Integral) or isinstance(k, bool) for k in (layer, head)):
            raise ValueError("non-integer alignment head")
        if not (0 <= layer < layers and 0 <= head < width):
            raise ValueError("alignment head outside this decoder")
        if head not in selected.setdefault(int(layer), []):
            selected[int(layer)].append(int(head))
    if not selected:
        raise ValueError("empty alignment head selection")
    return selected


def _aggregate(cross, heads, prompt_size, n, start, end, median_width):
    # Query prompt[-1] predicts the first content token, and the last
    # content token predicts the following boundary. Never use padded frames.
    if not cross:
        raise RuntimeError("word alignment requires eager decoder cross-attention")
    matrix = np.zeros((n + 1, end - start), dtype=np.float64)
    head_count = 0
    for layer, ids in heads.items():
        att = cross[layer]
        if (att is None or att.ndim != 4 or att.shape[0] != 1 or max(ids) >= att.shape[1]
                or att.shape[2] != n + prompt_size or att.shape[3] < end):
            raise RuntimeError("missing or incomplete decoder cross-attention")
        # Only transfer selected query rows. Limit temporary storage to one layer.
        view = att[0, :, prompt_size-1:, start:end]
        if len(ids) == 1:
            view = view[ids[0]:ids[0]+1]
        elif len(ids) != view.shape[0]:
            view = view[ids]
        x = view.detach().float().cpu().numpy()
        if not np.isfinite(x).all():
            raise RuntimeError("nonfinite decoder cross-attention")
        x = x - x.mean(axis=1, keepdims=True)
        scale = np.sqrt((x*x).mean(axis=1, keepdims=True))
        x /= np.maximum(scale, 1e-9)
        matrix += x.sum(axis=0, dtype=np.float64)
        head_count += len(ids)
    matrix /= head_count
    if matrix.shape[1] < 2 or not np.any(np.ptp(matrix, axis=1) > 1e-8):
        raise RuntimeError("no temporal contrast in cross-attention")
    # Median smoothing after head pooling keeps the no-head-metadata case
    # bounded even on decoders with hundreds of attention heads.
    radius = min(max(0, median_width // 2), (end - start - 1) // 2)
    if radius:
        pad = np.pad(matrix, ((0, 0), (radius, radius)), mode="reflect")
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(
            pad, 2*radius+1, axis=-1), axis=-1)
        if np.any(np.ptp(smooth, axis=1) > 1e-8):
            matrix = smooth
    return matrix


def _dtw(matrix):
    """Monotone path with an open left margin and an explicit terminal row.

    Each row can enter from above or diagonally and advance horizontally.
    Prefix maxima implement the exact row recurrence without a Python loop
    over frames. Co-timed tokens are allowed, never spread out artificially.
    """
    rows, frames = matrix.shape
    prev = np.zeros(frames, dtype=np.float64)
    trace = np.empty((rows, frames), dtype=np.int32)
    columns = np.arange(frames, dtype=np.int32)
    for i, value in enumerate(matrix):
        # EOS may absorb the rest of the utterance without a negative penalty.
        value = np.maximum(value, 0) if i == rows - 1 else value
        diag = np.r_[-np.inf, prev[:-1]]
        entry = np.maximum(diag, prev)
        acc = np.cumsum(value, dtype=np.float64)
        base = entry - np.r_[0.0, acc[:-1]]
        best = np.maximum.accumulate(base)
        # On ties prefer a diagonal advance, then a vertical step.
        enter_at = np.maximum.accumulate(np.where(base == best, columns, 0))
        trace[i] = enter_at * 2 + (diag[enter_at] >= prev[enter_at])
        prev = best + acc
    cuts = np.empty(rows, dtype=np.int64)
    j = frames - 1
    for i in range(rows - 1, -1, -1):
        entry, diagonal = divmod(int(trace[i, j]), 2)
        cuts[i] = entry
        j = entry - diagonal
    return cuts


def _word_groups(tok, tokens, lang, prepend, append):
    # Byte-pair pieces may split a UTF-8 codepoint. Decode complete prefixes
    # and accept only boundaries that agree with the full decoded string.
    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)
    full = decode(tokens)
    if not full.strip():
        return []
    parts = []
    left, prev = 0, ""
    for j in range(1, len(tokens) + 1):
        text = decode(tokens[:j])
        if text == prev or not (full.startswith(text) and text.startswith(prev)):
            continue
        parts.append([left, j, text[len(prev):]])
        left, prev = j, text
    parts[-1][1] = len(tokens)
    no_spaces = lang in {"zh", "ja", "th", "lo", "my", "yue", "km"}
    groups = []
    pending = None
    for begin, end, text in parts:
        if pending is not None:
            begin, text = pending[0], pending[1] + text
            pending = None
        bare = text.strip()
        if not bare or (text[0].isspace() and all(ch in prepend for ch in bare)):
            pending = (begin, text)
            continue
        attach = (not text[0].isspace() and not no_spaces) or all(ch in append for ch in bare)
        if groups and attach:
            groups[-1][1] = end
            groups[-1][2] += text
        else:
            groups.append([begin, end, text])
    if pending is not None:
        if groups:
            groups[-1][1] = len(tokens)
            groups[-1][2] += pending[1]
        else:
            groups = [[0, len(tokens), full]]
    if "".join(g[2] for g in groups) != full:
        raise RuntimeError("tokenizer boundaries do not reconstruct the transcript")
    return groups


def _clock_span(audio, step):
    # Digital padding inside the supplied slice can precede/follow the actual
    # sound. Preserve every original sample for feature extraction.
    start = int(np.argmax(audio != audio[0]))
    if not start:
        raise ValueError("constant audio has no acoustic word timing")
    tail = int(np.argmax(audio[::-1] != audio[-1]))
    first = start // step
    last = (len(audio) - (tail if tail >= step else 0) + step - 1) // step
    if last - first < 2:
        raise ValueError("not enough acoustic frames for word alignment")
    return first, last


def align(owner, pcm16: bytes, lang: str, tokens, *, task="transcribe",
          alignment_heads=None, encoded=None, prepend_punctuations="\"'“¿([{-",
          append_punctuations="\"'.。,，!！?？:：”)]}、"):
    """Align content IDs (no prompt, no EOS) using a resident eager HF Whisper.

    Returned word strings preserve spaces. Times are seconds relative to the
    input slice, on the model's acoustic grid. Probability is the arithmetic
    mean of teacher-forced, unsuppressed token posteriors for that word.
    No decoding, model reconfiguration or persistent KV state is performed.
    """
    audio = _samples(pcm16)
    ids = list(tokens)
    if len(audio) > _WINDOW:
        raise ValueError("align one segment of at most 30 seconds")
    if not ids:
        return []
    if not len(audio):
        raise ValueError("cannot align tokens to empty PCM")
    if (not isinstance(lang, str) or not lang.isalpha() or len(lang) not in (2, 3)
            or task not in ("transcribe", "translate")):
        raise ValueError("invalid language or task")
    vocab = owner.vocab
    try:
        prompt = [vocab["<|startoftranscript|>"], vocab[f"<|{lang}|>"],
                  vocab[f"<|{task}|>"], vocab["<|notimestamps|>"]]
        eos = vocab["<|endoftext|>"]
    except KeyError as e:
        raise ValueError("unsupported prompt language or task") from e
    extra = getattr(owner, "lexical_tokens", ())
    if any(not isinstance(k, Integral) or isinstance(k, bool) or not (0 <= k < eos or k in extra) for k in ids):
        raise ValueError("expected content token IDs without EOS or prompt")
    ids = list(map(int, ids))
    t, model = owner.torch, owner.model
    if model.training:
        raise RuntimeError("use a resident model in eval mode")
    cfg = model.config
    if getattr(cfg, "_attn_implementation", "eager") not in (None, "eager"):
        raise RuntimeError("word timestamps require attn_implementation='eager'")
    if len(ids) + len(prompt) > cfg.max_target_positions:
        raise ValueError("content exceeds decoder context")
    heads = _head_map(owner, alignment_heads)
    groups = _word_groups(owner.tok, ids, lang, prepend_punctuations, append_punctuations)
    if not groups:
        return []
    encoder = model.get_encoder()
    step = int(owner.fe.hop_length) * int(encoder.conv1.stride[0]) * int(encoder.conv2.stride[0])
    if owner.fe.sampling_rate != _RATE or step <= 0:
        raise ValueError("unexpected feature timebase")
    first, last = _clock_span(audio, step)
    with t.inference_mode():
        if encoded is None:
            ft = owner.fe([audio.astype(np.float32) / 32768.0], sampling_rate=_RATE,
                          return_tensors="pt", padding="max_length", truncation=False)
            x = ft.input_features.to(device=owner.device, dtype=owner.dtype)
            hs = encoder(x, output_attentions=False, return_dict=True).last_hidden_state
        else:
            if (encoded.shape != (1, cfg.max_source_positions, cfg.d_model) or
                    encoded.device.type != owner.device or encoded.dtype != owner.dtype):
                raise ValueError("invalid current encoder state")
            hs = encoded
        prompts = t.tensor([prompt + ids], device=owner.device, dtype=t.long)
        result = model.model.decoder(input_ids=prompts, encoder_hidden_states=hs, use_cache=False,
                                     output_attentions=True, return_dict=True)
        matrix = _aggregate(result.cross_attentions, heads, len(prompt), len(ids),
                            first, last, getattr(cfg, "median_filter_width", 7))
        hidden = result.last_hidden_state[:, len(prompt)-1:-1]
        del result  # Release decoder attention storage before projecting the vocabulary.
        logits = model.proj_out(hidden).float()
        prob = t.softmax(logits, dim=-1).gather(-1, prompts[:, len(prompt):, None])
        prob = prob[0, :, 0].cpu().numpy()
    if not np.isfinite(prob).all():
        raise RuntimeError("nonfinite teacher-forced probabilities")
    samples = np.minimum(len(audio), (_dtw(matrix) + first) * step)
    return [dict(word=word, start=int(samples[a]) / _RATE, end=int(samples[b]) / _RATE,
                 probability=float(np.mean(prob[a:b], dtype=np.float64))) for a, b, word in groups]


def on_timeline(words, begin_sample):
    """Copy relative words onto the original recording timeline."""
    if not isinstance(begin_sample, Integral) or isinstance(begin_sample, bool) or begin_sample < 0:
        raise ValueError("begin_sample must be a nonnegative integer")
    offset = int(begin_sample) / _RATE
    result = []
    previous = 0.0
    for word in words:
        a = _number(word["start"], "word start")
        b = _number(word["end"], "word end")
        if not previous <= a <= b:
            raise ValueError("non-monotone word timestamps")
        result.append(dict(word, start=offset+a, end=offset+b))
        previous = b
    return result
