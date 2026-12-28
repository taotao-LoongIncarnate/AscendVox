"""Whisper SDK calls on caller-owned Mel matrices or detached encoder states."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral

from audio.decode import RATE, pad_or_trim
from audio.vad import _number, _sample_cap, clip_ranges
from .alignment import absolute_time, check_encoder_output, prompt_for
from .shape import require
from .timestamps import TimestampGrid
from .tokenizer import Tokenizer
from .transcription import (
    Segment, TranscriptionOptions, Word, _decode, _isolated_anomaly, _languages, _masks,
    _prompt, _silent, _text_tokens, _validate_options, get_compression_ratio,
)


@dataclass(frozen=True)
class GenerationResult:
    """Selected complete hypothesis. Scores use the caller's length penalty."""
    sequences_ids: list[list[int]]
    sequences: list[list[str]]
    scores: list[float]
    no_speech_prob: float
    logits: list


def _validate(model, owner, tokenizer, opts):
    language, task = model._tokenizer_options(owner, tokenizer)
    require(isinstance(opts, TranscriptionOptions),
            "use info.transcription_options from this SDK")
    require(opts.task == task and (opts.language in (None, language) or opts.multilingual),
            "tokenizer and decoding task or language differ")
    width = max(map(len, owner.whisper_prompts.values()))
    _validate_options(opts, model.max_length - width, model.is_multilingual)
    return language, task


def _read_prompt(model, owner, prompt, language, task, opts):
    require(isinstance(prompt, (list, tuple)) and 0 < len(prompt) < model.max_length and
            all(isinstance(k, Integral) and not isinstance(k, bool) and 0 <= k < len(owner.vocab)
                for k in prompt), "expected decoder prompt token IDs within the model context")
    ids = list(map(int, prompt))
    template = prompt_for(owner, language, task)
    require(ids.count(template[0]) == 1, "expected a single start-of-transcript token")
    anchor = ids.index(template[0])
    if anchor:
        require(anchor > 1 and ids[0] == owner.vocab["<|startofprev|>"], "invalid prompt history")
        _text_tokens(owner, model._ctx.spec, ids[1:anchor], "prompt history")
    grid = None
    if ids[anchor:anchor+len(template)] != template:
        require(not opts.without_timestamps and template[-1] == owner.vocab["<|notimestamps|>"],
                "missing no-timestamps control")
        template = template[:-1]
        grid = TimestampGrid(owner)
    require(ids[anchor:anchor+len(template)] == template and
            (grid is not None or opts.timestamp_mode != "tokens"), "unexpected prompt controls")
    tail = ids[anchor+len(template):]
    prefixed = bool(grid and tail)
    if prefixed:
        require(len(tail) >= 2 and tail[0] == grid.ids[0], "timestamp prefix must start at zero")
        tail = tail[1:]
    _text_tokens(owner, model._ctx.spec, tail, "prefix")
    return ids, grid, prefixed


def _budget(model, opts, width, grid):
    left = model.max_length - width
    size = left if opts.max_new_tokens is None else opts.max_new_tokens
    require((3 if grid else 1) <= size <= left, "prompt and token budget exceed the decoder context")
    return replace(opts, max_new_tokens=size)


def generate_one(model, encoder_output, prompt, tokenizer, options):
    """Use the same per-temperature search as waveform transcription."""
    with model._gate:
        owner = model._check()
        language, task = _validate(model, owner, tokenizer, options)
        ids, grid, prefixed = _read_prompt(model, owner, prompt, language, task, options)
        bounded = _budget(model, options, len(ids), grid)
        mask, first = _masks(owner, model._ctx.spec, bounded, grid)
        with owner.torch.inference_mode():
            check_encoder_output(owner, encoder_output, 1)
            row, = _decode(owner, encoder_output, [ids], bounded, mask, first, grid, [30 * RATE])
    # The high-level renderer restores the starting time from a supplied
    # prefix. Exclude that prompt marker from the generated sequence here.
    tokens = row.tokens[int(prefixed):]
    require(tokens, "empty generated sequence")
    score = row.avg_logprob * (len(tokens) + 1) / len(tokens)**options.length_penalty
    pieces = [tokenizer.tokenizer.id_to_token(k) for k in tokens]
    result = GenerationResult([tokens], [pieces], [score], row.no_speech_prob, [])
    ratio = get_compression_ratio(tokenizer.decode(tokens).strip())
    return result, row.avg_logprob, row.temperature, ratio


def _metadata(chunks, count, words):
    require(isinstance(chunks, (tuple, list)) and len(chunks) == count,
            "one metadata object is required per feature row")
    spans = []
    for meta in chunks:
        require(isinstance(meta, Mapping) and "offset" in meta and "duration" in meta,
                "chunk metadata requires offset and duration in seconds")
        start = _number(meta["offset"], "offset")
        duration = _number(meta["duration"], "duration")
        require(start + duration > start and duration <= 30., "invalid chunk duration or offset")
        samples = round(duration * RATE)
        require(samples >= (320 if words else 1), "chunk too short for requested timing")
        spans.append((round(start * RATE), samples))
    return spans


def _batch(model, features, tokenizer, opts, chunks=None):
    owner = model._check()
    language, _ = _validate(model, owner, tokenizer, opts)
    require(getattr(features, "ndim", None) == 3 and 1 <= len(features) <= 16,
            "pass a batch of 1 to 16 padded Mel matrices")
    size = len(features)
    spans = [(0, 30 * RATE)] * size if chunks is None else _metadata(chunks, size, opts.word_timestamps)
    grid = TimestampGrid(owner) if opts.timestamp_mode == "tokens" else None
    # Each raw batch member is independent. Upstream uses only the first
    # temperature and tokenizes the initial string literally in this method.
    opts = replace(opts, temperatures=(opts.temperatures[0],))
    history = opts.initial_prompt
    if isinstance(history, str):
        history = tokenizer.encode(history)
    spec = model._ctx.spec
    history = _text_tokens(owner, spec, history, "initial_prompt")
    hotwords = _text_tokens(owner, spec, opts.hotwords, "hotwords")
    prefix = _text_tokens(owner, spec, opts.prefix, "prefix")
    mask, first = _masks(owner, spec, opts, grid)
    states = model.encode(features)
    languages = [language] * size
    if opts.multilingual and len(model.supported_languages) > 1:
        languages = [rank[0][0] for rank in _languages(owner, states, model.supported_languages)]
    prompts = [_prompt(owner, lang, opts, model.max_length, history, prefix, hotwords, grid)
               for lang in languages]
    rows = []
    capacity = 16 // (opts.best_of if opts.temperatures[0] else opts.beam_size)
    while len(rows) < size:
        i = len(rows)
        end = i + 1
        while end < min(size, i+capacity) and len(prompts[end]) == len(prompts[i]):
            end += 1
        bounded = _budget(model, opts, len(prompts[i]), grid)
        block = _decode(owner, states[i:end], prompts[i:end], bounded, mask, first, grid,
                        [length for _, length in spans[i:end]])
        rows.extend(block)
    return states, rows, languages, spans, grid, bool(grid and prefix)


def generate_batch(model, features, tokenizer, options):
    with model._gate:
        with model._check().torch.inference_mode():
            states, rows, _, _, _, prefixed = _batch(model, features, tokenizer, options)
            return states, [dict(tokens=row.tokens[int(prefixed):], avg_logprob=row.avg_logprob,
                                 no_speech_prob=row.no_speech_prob) for row in rows]


def _render(model, state, tokenizer, options, row, language, span, grid, last):
    origin, samples = span
    # Low-level add_word_timestamps expresses seek in whole 10 ms frames.
    # Restore any finer input offset after the alignment's centisecond clock.
    residual = origin % 160 if options.word_timestamps else 0
    base = origin - residual
    tok = tokenizer
    if language != tokenizer.language_code:
        tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, options.task, language)
    parts = grid.split(row.tokens, samples) if grid else [(0, samples, row.tokens, row.tokens)]
    sections = []
    for begin, end, content, tokens in parts:
        text = tok.decode(content)
        require(text.strip(), "empty generated sequence")
        sections.append(dict(start=(base + begin)/RATE, end=(base + end)/RATE,
                             seek=origin // 160, text=text, tokens=tokens,
                             compression_ratio=get_compression_ratio(text),
                             avg_logprob=row.avg_logprob, no_speech_prob=row.no_speech_prob))
    require(sections, "incomplete generated sequence")
    if options.word_timestamps:
        if origin / RATE < last:
            last = 0.
        last = model.add_word_timestamps(
            [sections], tok, state, samples // 160,
            options.prepend_punctuations, options.append_punctuations, max(0., last - residual/RATE))
        if residual:
            for section in sections:
                for item in [section, *section["words"]]:
                    item["start"] = absolute_time(residual, item["start"])
                    item["end"] = absolute_time(residual, item["end"])
            last = absolute_time(residual, last)
    return sections, last


def forward_batch(pipeline, features, tokenizer, chunks, options):
    """Render independent encoded windows on their original, uncompressed clock."""
    model = pipeline.model
    require(chunks is not None, "pass one offset and duration per input")
    with model._gate:
        with model._check().torch.inference_mode():
            states, rows, languages, spans, grid, _ = _batch(model, features, tokenizer, options, chunks)
            outputs = []
            last = pipeline.last_speech_timestamp
            for i, (row, lang, span) in enumerate(zip(rows, languages, spans, strict=True)):
                sections, last = _render(model, states[i:i+1], tokenizer, options, row, lang, span, grid, last)
                outputs.append(sections)
            if options.word_timestamps:
                pipeline.last_speech_timestamp = last
            return outputs


def _frame_windows(opts, n):
    """Round explicit cuts to the closest Mel frame on the original recording."""
    limit = _sample_cap(opts.chunk_length, 100)
    require(limit >= 1, "feature windows must contain at least one Mel frame")
    clips = clip_ranges(opts.clip_timestamps, n * 160, limit / 100)
    if clips is None:
        yield from ((a, min(a + limit, n)) for a in range(0, n, limit))
    else:
        for left, right in clips:
            a, b = round(left / 160), round(right / 160)
            require(a < b, "clip shorter than one Mel frame")
            yield a, b


def generate_segments(model, features, tokenizer, opts, log_progress, encoder_output):
    """Decode caller-provided audio features with one trailing guard frame."""
    require(type(log_progress) is bool, "log_progress must be boolean")
    with model._gate:
        owner = model._check()
        language, _ = _validate(model, owner, tokenizer, opts)
        np = owner.np
        x = np.asarray(features)
        require(x.ndim == 2 and x.shape[0] == model._ctx.geom.num_mel_bins and
                x.shape[1] >= 1 and x.dtype.kind == "f", "pass Mel features with one trailing guard frame")
        require(all(np.isfinite(x[:, i:i+3000]).all() for i in range(0, x.shape[1], 3000)),
                "nonfinite input features")
        if encoder_output is not None:
            check_encoder_output(owner, encoder_output, 1)
        grid = TimestampGrid(owner) if opts.timestamp_mode == "tokens" else None
        mask, first = _masks(owner, model._ctx.spec, opts, grid)
        initial, prefix, hints = (_text_tokens(owner, model._ctx.spec, value, label) for value, label in
                                  ((opts.initial_prompt, "initial_prompt"), (opts.prefix, "prefix"),
                                   (opts.hotwords, "hotwords")))
        del owner
    windows = _frame_windows(opts, x.shape[1] - 1)
    if log_progress:
        from tqdm import tqdm
        windows = tqdm(windows, unit="windows")
    history, number, last = initial, 0, 0.
    for index, (a, b) in enumerate(windows):
        require(not opts.word_timestamps or b-a >= 2, "word timing needs at least two Mel frames")
        with model._gate:
            owner = model._check()
            with owner.torch.inference_mode():
                if index == 0 and a == 0 and encoder_output is not None:
                    state = encoder_output
                else:
                    state = model.encode(pad_or_trim(x[:, a:b]))
                encoder_output = None
                lang = language
                if opts.multilingual and len(model.supported_languages) > 1:
                    lang = _languages(owner, state, model.supported_languages)[0][0][0]
                past = initial if opts.repeat_initial_prompt else history
                prompt = _prompt(owner, lang, opts, model.max_length, past, prefix if not a else [], hints, grid)
                bounded = _budget(model, opts, len(prompt), grid)
                samples = (b - a) * 160
                row, = _decode(owner, state, [prompt], bounded, mask, first, grid, [samples])
                sections = []
                if not _silent(row, opts):
                    sections, last = _render(model, state, tokenizer, opts, row, lang,
                                              (a * 160, samples), grid, last)
                    if grid is None and not opts.word_timestamps:
                        # Match the public feature iterator's frame-clock arithmetic.
                        # Dividing the absolute sample end changes rounding by one ULP.
                        tick = model.feature_extractor.time_per_frame
                        sections[0].update(start=a * tick, end=a * tick + (b - a) * tick)
            del owner, state
        tokens = []
        for section in sections:
            words = section.get("words")
            if words is not None:
                words = [Word(**word) for word in words]
                if words and _isolated_anomaly(words, a / 100, b / 100, opts.hallucination_silence_threshold):
                    continue
            section["words"] = words
            section["compression_ratio"] = get_compression_ratio(section["text"].strip())
            tokens.extend(section["tokens"])
            number += 1
            with model._gate:
                model._check()
            yield Segment(id=number, temperature=row.temperature, language=lang, **section)
        if tokens and opts.condition_on_previous_text and row.temperature <= opts.prompt_reset_on_temperature:
            history = (history + (grid.text(tokens) if grid else tokens))[-(model.max_length // 2 - 1):]
        else:
            history = []
