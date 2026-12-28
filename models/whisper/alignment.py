"""Whisper attention alignment and word time reconstruction."""
from __future__ import annotations
from collections.abc import Mapping
from numbers import Integral
import math
import numpy as np
from audio.vad import _samples, _number, _RATE, _WINDOW
from .tokenizer import unicode_pieces


def prompt_for(owner, language, task):
    """Use the same verified template for transcription and teacher forcing."""
    if task not in ("transcribe", "translate"):
        raise ValueError("unknown task")
    multilingual = getattr(owner, "gen", {}).get("is_multilingual", True)
    if not multilingual and (language != "en" or task != "transcribe"):
        raise ValueError("English-only models require English transcription")
    vocab = owner.vocab
    templates = getattr(owner, "whisper_prompts", None)
    try:
        if templates is not None:
            prompt = list(templates[language])
        else:
            # Direct callers of align() can supply a local HF owner.
            prompt = [vocab["<|startoftranscript|>"]]
            if multilingual:
                prompt.extend([vocab[f"<|{language}|>"], vocab["<|transcribe|>"]])
            prompt.append(vocab["<|notimestamps|>"])
        if task == "translate":
            transcribe = vocab["<|transcribe|>"]
            if prompt.count(transcribe) != 1:
                raise ValueError("no replaceable task in the registered prompt")
            prompt[prompt.index(transcribe)] = vocab["<|translate|>"]
        return prompt
    except KeyError as e:
        raise ValueError("unsupported prompt language or task") from e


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


def _smooth(values, radius):
    """Reflect at the true ends of the acoustic interval, independently per row."""
    pad = np.pad(values, ((0, 0), (radius, radius)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(pad, 2 * radius + 1, axis=-1)
    # np.median copies its input. Bound the temporary copy for wide filters.
    block = max(1, (16 << 20) // windows[0].nbytes)
    out = np.empty_like(values)
    for begin in range(0, len(values), block):
        np.median(windows[begin:begin+block], axis=-1, out=out[begin:begin+block])
    return out


def _aggregate(cross, heads, prompt_size, n, start, end, median_width, *, closed=False):
    # Query prompt[-1] predicts the first content token, and the last
    # content token predicts the following boundary. Never use padded frames.
    if not cross:
        raise RuntimeError("word alignment requires eager decoder cross-attention")
    matrix = np.zeros((n + 1, end - start), dtype=np.float64)
    head_count = 0
    for layer, ids in heads.items():
        att = cross[layer]
        if (att is None or att.ndim != 4 or att.shape[0] != 1 or max(ids) >= att.shape[1]
                or att.shape[2] != n + prompt_size + int(closed) or att.shape[3] < end):
            raise RuntimeError("missing or incomplete decoder cross-attention")
        if closed:
            # find_alignment normalizes each head over all queries, including
            # the prompt and EOT. HF returns softmax probabilities for the
            # full 30 s window. Condition them on the unpadded frames first.
            # Only hold one head's smoothing workspace at a time.
            radius = median_width // 2
            for head in ids:
                x = att[0, head, :, start:end].detach().float().cpu().numpy()
                total = x.sum(axis=1, keepdims=True)
                if not np.isfinite(total).all() or (total <= 0).any():
                    raise RuntimeError("no finite attention on the supplied frames")
                x = x / total
                x -= x.mean(axis=0, keepdims=True)
                x /= np.maximum(np.sqrt((x*x).mean(axis=0, keepdims=True)), 1e-20)
                x = x[prompt_size-1:-1]
                if 0 < radius < x.shape[1]:
                    x = _smooth(x, radius)
                matrix += x
            head_count += len(ids)
            continue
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
    if closed:
        return matrix
    if matrix.shape[1] < 2 or not np.any(np.ptp(matrix, axis=1) > 1e-8):
        raise RuntimeError("no temporal contrast in cross-attention")
    # Median smoothing after head pooling keeps the no-head-metadata case
    # bounded even on decoders with hundreds of attention heads.
    radius = min(max(0, median_width // 2), (end - start - 1) // 2)
    if radius:
        smooth = _smooth(matrix, radius)
        if np.any(np.ptp(smooth, axis=1) > 1e-8):
            matrix = smooth
    return matrix


def _dtw(matrix, word_ends=(), *, closed=False):
    """Monotone path with an explicit terminal row.

    Each row can enter from above or diagonally and advance horizontally.
    Prefix maxima implement the exact row recurrence without a Python loop
    over frames. With enough evidence frames, cross each word boundary
    diagonally. This is a constraint on the path, never post-hoc interpolation.
    Within a word byte-pair tokens can still occupy the same frame. The raw
    find_alignment API uses fixed endpoints and permits zero-duration words.
    """
    rows, frames = matrix.shape
    required = set(word_ends)
    if len(required) >= frames:
        # No feasible positive-duration path. Keep genuine ties on tiny spans.
        required.clear()
    prev = np.zeros(frames, dtype=np.float64)
    trace = np.empty((rows, frames), dtype=np.int32)
    columns = np.arange(frames, dtype=np.int32)
    for i, value in enumerate(matrix):
        # EOS may absorb the rest of the utterance without a negative penalty.
        value = np.maximum(value, 0) if i == rows - 1 and not closed else value
        diag = np.r_[-np.inf, prev[:-1]]
        entry = diag if i in required else np.maximum(diag, prev)
        if closed and i == 0:
            entry[1:] = -np.inf
        acc = np.cumsum(value, dtype=np.float64)
        base = entry - np.r_[0.0, acc[:-1]]
        best = np.maximum.accumulate(base)
        # A closed path favors staying on the same row on ties.
        enters = base > np.r_[-np.inf, best[:-1]] if closed else base == best
        enter_at = np.maximum.accumulate(np.where(enters, columns, 0))
        trace[i] = enter_at * 2 + (1 if i in required else diag[enter_at] >= prev[enter_at])
        prev = best + acc
    cuts = np.empty(rows, dtype=np.int64)
    j = frames - 1
    for i in range(rows - 1, -1, -1):
        entry, diagonal = divmod(int(trace[i, j]), 2)
        cuts[i] = entry
        j = entry - diagonal
    return cuts


def merge_punctuations(alignment, prepended, appended):
    """Attach punctuation to lexical groups while retaining alignment slots.

    The token IDs and spelling move to the receiving entry. Its time range
    and probability stay attached to its original lexical prediction.
    """
    if not isinstance(prepended, str) or not isinstance(appended, str):
        raise ValueError("punctuation sets must be strings")
    if not alignment:
        return

    def join(target, mark, before):
        left, right = (mark, target) if before else (target, mark)
        for field in ("word", "tokens"):
            target[field] = left[field] + right[field]
        mark.update(word="", tokens=[])

    recipient = alignment[-1]
    for mark in reversed(alignment[:-1]):
        text = mark["word"]
        if text.startswith(" ") and text.strip() in prepended:
            join(recipient, mark, True)
        else:
            recipient = mark
    recipient = alignment[0]
    for mark in alignment[1:]:
        if mark["word"] in appended and not recipient["word"].endswith(" "):
            join(recipient, mark, False)
        else:
            recipient = mark


def _punctuation_limits(path, prepend, append):
    durations = [w["end"] - w["start"] for w in path if w["end"] > w["start"]]
    typical = min(float(np.median(durations)), .7) if durations else 0.
    if durations:
        stops = ".。!！?？"
        for preceding, current in zip(path, path[1:]):
            if current["end"] - current["start"] > 2 * typical:
                if current["word"] in stops:
                    current["end"] = current["start"] + 2 * typical
                elif preceding["word"] in stops:
                    current["start"] = current["end"] - 2 * typical
    merge_punctuations(path, prepend, append)
    return typical


def _align_edges(words, begin, end, typical, last_speech):
    """Balance raw attention times and segment bounds after sentence pauses."""
    head, tail = words[0], words[-1]
    limit = typical * 2
    second = words[1] if len(words) > 1 else None
    long_first = head["end"] - head["start"] > limit
    long_pair = second is not None and second["end"] - head["start"] > 2 * limit
    if (long_first or long_pair) and head["end"] - last_speech > 2 * limit:
        if second is not None and second["end"] - second["start"] > limit:
            cut = max(second["end"] * .5, second["end"] - limit)
            head["end"] = second["start"] = cut
        head["start"] = max(0., head["end"] - limit)
    if head["start"] < begin - .5 and begin < head["end"]:
        head["start"] = max(0., min(begin, head["end"] - typical))
    else:
        begin = head["start"]
    if tail["start"] < end and end + .5 < tail["end"]:
        tail["end"] = max(end, tail["start"] + typical)
    else:
        end = tail["end"]
    return begin, end


def attach_words(model, owner, windows, tokenizer, states, frames, prepend, append, last_speech):
    """Attach raw alignment groups to caller-owned segment dictionaries.

    Validate the entire batch and prepare all updates before mutating any
    dictionary. This API intentionally follows raw word grouping, including
    zero-duration entries. The high-level subtitle path uses align_parts.
    """
    if not isinstance(windows, (tuple, list)) or len(windows) > 16:
        raise ValueError("expected up to 16 segment windows")
    if not windows:
        return None
    if not isinstance(prepend, str) or not isinstance(append, str):
        raise ValueError("punctuation sets must be strings")
    latest = _number(last_speech, "last_speech_timestamp")
    lexical = getattr(owner, "lexical_tokens", ())
    special = getattr(owner, "special_below_eos", ())
    inputs, groups, seen = [], [], set()
    for window in windows:
        if not isinstance(window, (tuple, list)) or not window:
            raise ValueError("each window must provide at least one segment dictionary")
        ids, spans = [], []
        for row in window:
            if not isinstance(row, dict) or id(row) in seen or not {"tokens", "start", "end", "seek"} <= row.keys():
                raise ValueError("each segment needs its own dictionary with tokens, start, end and seek")
            seen.add(id(row))
            start = _number(row["start"], "start")
            end = _number(row["end"], "end")
            seek = row["seek"]
            if (not isinstance(seek, Integral) or isinstance(seek, bool) or seek < 0 or start > end
                    or seek != window[0]["seek"]):
                raise ValueError("invalid window seek or segment boundaries")
            tokens = row["tokens"]
            if not isinstance(tokens, (tuple, list)) or any(
                    not isinstance(t, Integral) or isinstance(t, bool)
                    or not 0 <= t < len(owner.vocab) for t in tokens):
                raise ValueError("expected token IDs in the model vocabulary")
            content = [int(t) for t in tokens if t not in special and (t < tokenizer.eot or t in lexical)]
            spans.append((row, start, end, len(content)))
            ids.extend(content)
        groups.append((int(window[0]["seek"]) / model.frames_per_second, spans))
        inputs.append(ids)
    alignments = model.find_alignment(tokenizer, inputs, states, frames)
    updates = []
    for (offset, spans), tokens, path in zip(groups, inputs, alignments, strict=True):
        if [t for word in path for t in word["tokens"]] != tokens:
            raise RuntimeError("incomplete raw alignment path")
        typical = _punctuation_limits(path, prepend, append)
        cursor = iter(path)
        for row, start, end, remaining in spans:
            words = []
            while remaining > 0:
                word = next(cursor, None)
                if word is None:
                    break
                remaining -= len(word["tokens"])
                if word["word"]:
                    words.append(dict(word=word["word"], probability=float(word["probability"]),
                                      start=round(offset + float(word["start"]), 2),
                                      end=round(offset + float(word["end"]), 2)))
            if words:
                start, end = _align_edges(words, start, end, typical, latest)
                latest = end
            updates.append((row, dict(start=start, end=end, words=words)))
    for row, values in updates:
        row.update(values)
    return latest


def _word_groups(tok, tokens, lang, prepend, append):
    # Byte-pair pieces may split a UTF-8 codepoint. Decode complete prefixes
    # and accept only boundaries that agree with the full decoded string.
    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)
    full = decode(tokens)
    if not full.strip():
        return []
    parts = [list(piece) for piece in unicode_pieces(tokens, decode, full)]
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
        # Keep the last lexical cut as well as the full token range. A
        # standalone comma can span a pause, but an apostrophe followed by
        # another subword is internal to the word and must stay on its clock.
        mark = all(ch in append for ch in bare)
        if groups and (mark or (not text[0].isspace() and not no_spaces)):
            groups[-1][1] = end
            groups[-1][2] += text
            if not mark:
                groups[-1][3] = end
        else:
            groups.append([begin, end, text, begin if mark else end])
    if pending is not None:
        if groups:
            groups[-1][1] = groups[-1][3] = len(tokens)
            groups[-1][2] += pending[1]
        else:
            groups = [[0, len(tokens), full, len(tokens)]]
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


def _teacher_inputs(owner, lang, task, ids, *, closed):
    prompt = prompt_for(owner, lang, task)
    eos = owner.vocab["<|endoftext|>"]
    extra = getattr(owner, "lexical_tokens", ())
    special = getattr(owner, "special_below_eos", ())
    if any(not isinstance(k, Integral) or isinstance(k, bool) or k in special
           or not (0 <= k < eos or k in extra) for k in ids):
        raise ValueError("expected content token IDs without EOS or prompt")
    ids = list(map(int, ids))
    model = owner.model
    if model.training:
        raise RuntimeError("use a resident model in eval mode")
    cfg = model.config
    if getattr(cfg, "_attn_implementation", "eager") not in (None, "eager"):
        raise RuntimeError("word timestamps require attn_implementation='eager'")
    if len(ids) + len(prompt) + int(closed) > cfg.max_target_positions:
        raise ValueError("content exceeds decoder context")
    return prompt, ids


def _teacher(owner, hs, heads, prompt, ids, first, last, width, *, closed):
    t, model = owner.torch, owner.model
    eos = owner.vocab["<|endoftext|>"]
    sequence = prompt + ids + ([eos] if closed else [])
    prompts = t.tensor([sequence], device=owner.device, dtype=t.long)
    result = model.model.decoder(input_ids=prompts, encoder_hidden_states=hs, use_cache=False,
                                 output_attentions=True, return_dict=True)
    matrix = _aggregate(result.cross_attentions, heads, len(prompt), len(ids),
                        first, last, width, closed=closed)
    hidden = result.last_hidden_state[:, len(prompt)-1:len(prompt)-1+len(ids)]
    del result  # Release decoder attention storage before projecting the vocabulary.
    logits = model.proj_out(hidden).float()
    if closed:
        # Raw alignment reports probabilities conditioned on text tokens.
        # Registered fine-tuned vocabularies may have content above EOT.
        extra = getattr(owner, "lexical_tokens", ())
        if extra:
            controls = sorted(set(range(eos, logits.shape[-1])) - set(extra))
            logits[..., controls] = -math.inf
        else:
            logits = logits[..., :eos]
        special = getattr(owner, "special_below_eos", ())
        if special:
            logits[..., sorted(special)] = -math.inf
    targets = prompts[:, len(prompt):len(prompt)+len(ids), None]
    prob = t.softmax(logits, dim=-1).gather(-1, targets)[0, :, 0].cpu().numpy()
    if not np.isfinite(prob).all():
        raise RuntimeError("nonfinite teacher-forced probabilities")
    return matrix, prob


def check_encoder_output(owner, encoder_output, n):
    """Check the externally supplied tensor before decoding a raw feature batch."""
    cfg, t = owner.model.config, owner.torch
    if (not t.is_tensor(encoder_output) or
            encoder_output.shape != (n, cfg.max_source_positions, cfg.d_model) or
            encoder_output.device.type != owner.device or encoder_output.dtype != owner.dtype or
            encoder_output.requires_grad):
        raise ValueError("pass one detached encoder output per input")
    if not t.isfinite(encoder_output).all().item():
        raise ValueError("nonfinite encoder output")


def find_alignment(owner, tokenizer, task, text_tokens, encoder_output, num_frames, median_filter_width):
    """Raw token-to-frame paths on detached, already encoded model windows."""
    if not isinstance(text_tokens, (list, tuple)) or len(text_tokens) > 16:
        raise ValueError("expected a batch of up to 16 text token lists")
    if not text_tokens:
        return []
    cfg, t = owner.model.config, owner.torch
    n = len(text_tokens)
    check_encoder_output(owner, encoder_output, n)
    if (not isinstance(median_filter_width, Integral) or isinstance(median_filter_width, bool)
            or median_filter_width < 1 or median_filter_width % 2 == 0):
        raise ValueError("expected a positive odd median_filter_width")
    if isinstance(num_frames, Integral):
        num_frames = [num_frames] * n
    if not isinstance(num_frames, (tuple, list)) or len(num_frames) != n or any(
            not isinstance(f, Integral) or isinstance(f, bool) or not 2 <= f <= 2 * cfg.max_source_positions
            for f in num_frames):
        raise ValueError("provide 2 to 3000 actual Mel frames for each encoded window")
    if any(not isinstance(ids, (list, tuple)) for ids in text_tokens):
        raise ValueError("text_tokens must contain a list of content IDs for each row")
    sequences = [_teacher_inputs(owner, tokenizer.language_code, task, ids, closed=True)
                 for ids in text_tokens]
    heads = _head_map(owner, None)
    results = []
    # Independent rows keep all attention and probability workspace local,
    # including for unequal sequence lengths and frame counts.
    with t.inference_mode():
        for i, (prompt, ids) in enumerate(sequences):
            row = []
            results.append(row)
            if not ids:
                continue
            matrix, prob = _teacher(owner, encoder_output[i:i+1], heads, prompt, ids, 0,
                                    int(num_frames[i]) // 2, int(median_filter_width), closed=True)
            cuts = _dtw(matrix, closed=True)
            start = 0
            for text, tokens in zip(*tokenizer.split_to_word_tokens(ids), strict=True):
                end = start + len(tokens)
                row.append(dict(word=text, tokens=tokens, start=int(cuts[start]) / 50,
                                end=int(cuts[end]) / 50,
                                probability=float(np.mean(prob[start:end], dtype=np.float64))))
                start = end
            if start != len(ids):
                raise RuntimeError("incomplete alignment token coverage")
    return results


def align(owner, pcm16: bytes, lang: str, tokens, *, task="transcribe",
          alignment_heads=None, encoded=None, sample_bounds=None, prepend_punctuations="\"'“¿([{-",
          append_punctuations="\"'.。,，!！?？:：”)]}、"):
    """Align content IDs (no prompt, no EOS) using a resident eager HF Whisper.

    Returned word strings preserve spaces. Times are seconds relative to the
    input slice, on the model's acoustic grid. Probability is the arithmetic
    mean of teacher-forced, unsuppressed token posteriors for that word.
    No decoding, model reconfiguration or persistent KV state is performed.
    """
    return align_parts(owner, pcm16, lang, [(sample_bounds, tokens)], task=task,
                       alignment_heads=alignment_heads, encoded=encoded,
                       prepend_punctuations=prepend_punctuations,
                       append_punctuations=append_punctuations)[0]


def align_parts(owner, pcm16, lang, parts, *, task, alignment_heads=None, encoded=None,
                prepend_punctuations, append_punctuations, lexical_ends=False):
    """Use one teacher-forced sequence for all timestamp pairs in this window.

    A pair's (start, end) is in original samples relative to this encoder
    state. Text is grouped within each interval to retain exact boundaries.
    """
    audio = _samples(pcm16)
    if len(audio) > _WINDOW:
        raise ValueError("align one segment of at most 30 seconds")
    parts = [(bounds, list(tokens)) for bounds, tokens in parts]
    ids = [k for _, tokens in parts for k in tokens]
    if not ids:
        return [[] for _ in parts]
    if not len(audio):
        raise ValueError("cannot align tokens to empty PCM")
    if (not isinstance(lang, str) or not lang.isalpha() or len(lang) not in (2, 3)
            or task not in ("transcribe", "translate")):
        raise ValueError("invalid language or task")
    prompt, ids = _teacher_inputs(owner, lang, task, ids, closed=False)
    t, model = owner.torch, owner.model
    cfg = model.config
    heads = _head_map(owner, alignment_heads)
    output_language = "en" if task == "translate" else lang
    encoder = model.get_encoder()
    step = int(owner.fe.hop_length) * int(encoder.conv1.stride[0]) * int(encoder.conv2.stride[0])
    if owner.fe.sampling_rate != _RATE or step <= 0:
        raise ValueError("unexpected feature timebase")
    first, last = _clock_span(audio, step)
    spans = []
    cursor = previous = 0
    for bounds, tokens in parts:
        start, end = bounds if bounds is not None else (0, len(audio))
        if (any(not isinstance(k, Integral) or isinstance(k, bool) for k in (start, end))
                or not previous <= start < end <= len(audio)):
            raise ValueError("invalid word alignment bounds")
        previous = end
        left, right = max(first, math.ceil(start / step)), min(last, math.ceil(end / step))
        if right - left < 2:
            raise ValueError("not enough acoustic frames inside timestamp pair")
        stop = cursor + len(tokens)
        groups = _word_groups(owner.tok, ids[cursor:stop], output_language,
                              prepend_punctuations, append_punctuations)
        spans.append((cursor, stop, left, right, groups))
        cursor = stop
    if not any(span[-1] for span in spans):
        return [[] for _ in spans]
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
        matrix, prob = _teacher(owner, hs, heads, prompt, ids, first, last,
                                getattr(cfg, "median_filter_width", 7), closed=False)
    aligned = []
    for begin, stop, left, right, groups in spans:
        view = matrix[begin:stop+1, left-first:right-first]
        if groups and not np.any(np.ptp(view, axis=1) > 1e-8):
            raise RuntimeError("no temporal contrast inside timestamp pair")
        cuts = _dtw(view, (b for _, b, _, _ in groups))
        samples = (cuts + left) * step
        words = []
        for a, b, word, lexical in groups:
            # The required diagonal at a word boundary can account for
            # one frame on its own. Only detach a longer punctuation pause
            # when a positive lexical duration remains. Score all tokens.
            edge = b
            if lexical_ends and cuts[lexical] > cuts[a] and cuts[b] - cuts[lexical] > 1:
                edge = lexical
            words.append(dict(word=word, start=int(samples[a]) / _RATE, end=int(samples[edge]) / _RATE,
                              probability=float(np.mean(prob[begin+a:begin+b], dtype=np.float64))))
        aligned.append(words)
    return aligned


def absolute_time(begin_sample, relative_seconds):
    """Compose two sample-grid positions before converting to seconds."""
    return (int(begin_sample) + round(relative_seconds * _RATE)) / _RATE


def on_timeline(words, begin_sample):
    """Copy relative words onto the original recording timeline."""
    if not isinstance(begin_sample, Integral) or isinstance(begin_sample, bool) or begin_sample < 0:
        raise ValueError("begin_sample must be a nonnegative integer")
    result = []
    previous = 0.0
    for word in words:
        a = _number(word["start"], "word start")
        b = _number(word["end"], "word end")
        if not previous <= a <= b:
            raise ValueError("non-monotone word timestamps")
        result.append(dict(word, start=absolute_time(begin_sample, a), end=absolute_time(begin_sample, b)))
        previous = b
    return result
