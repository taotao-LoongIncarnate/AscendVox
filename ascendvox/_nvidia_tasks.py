"""Common task bindings. Model discovery and validation need no inference packages."""
from dataclasses import asdict, dataclass
from pathlib import Path

from .registry import Endpoint, TaskCommand


@dataclass(frozen=True)
class RecognitionInfo:
    sample_rate: int
    frame_seconds: float
    language: str | None
    target_language: str | None
    stop: str


def _at(value, index):
    return value[index] if isinstance(value, (tuple, list)) else value


def _language(value, batch):
    if value is None:
        return
    items = value if batch and isinstance(value, (tuple, list)) else (value,)
    if not items or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError("expected explicit language codes")


def _code(value):
    # NeMo exports also accept a language enclosed in a control token.
    value = value.strip().casefold()
    return value[2:-2] if value.startswith("<|") and value.endswith("|>") else value


def _validate(family, batch, *, task, language=None, target_language=None, pnc=None,
              max_new_tokens=None, batch_size=None, order=None):
    _language(language, batch)
    _language(target_language, batch)
    if not batch and (batch_size is not None or order is not None):
        raise ValueError("batch_size and order require a batch")
    if family != "canary" and any(v is not None for v in (target_language, pnc, max_new_tokens)):
        raise ValueError("translation, pnc and max_new_tokens require Canary")
    if family == "parakeet" and language is not None:
        raise ValueError("Parakeet does not accept a language prompt")
    if family == "canary":
        if language is None:
            raise ValueError("specify the Canary source language with language")
        if task == "translate":
            if target_language is None:
                raise ValueError("specify target_language for translation")
            sizes = {len(v) for v in (language, target_language) if isinstance(v, (list, tuple))}
            if len(sizes) > 1 or any(_code(_at(language, i)) == _code(_at(target_language, i))
                                     for i in range(next(iter(sizes), 1))):
                raise ValueError("choose a different target for each source language")
        elif target_language is not None:
            raise ValueError("use translate for a target language")


def _recording(family, batch):
    def validate(**kw):
        if {"source_lang", "target_lang", "return_hypotheses"} & kw.keys():
            raise ValueError("use language and target_language here, or use the engine's transcribe method")
        _validate(family, batch, **kw)

    def call(model, inputs, *, task, language=None, target_language=None, **settings):
        from . import Transcript

        validate(task=task, language=language, target_language=target_language, **settings)
        if batch != isinstance(inputs, (list, tuple)) or (batch and not inputs):
            raise ValueError("use one recording for single or a nonempty list/tuple for batch")
        options = (dict(source_lang=language, target_lang=language if task == "transcribe" else target_language)
                   if family == "canary" else dict(language=language))
        answers = model.transcribe(inputs, return_hypotheses=True, **options, **settings)
        if len(answers) != (len(inputs) if batch else 1):
            raise RuntimeError("unexpected number of speech hypotheses")
        results = []
        for i, row in enumerate(answers):
            info = RecognitionInfo(model.sample_rate, model.frame_seconds, _at(language, i),
                                   _at(target_language, i), row.stop)
            # Keep NeMo token IDs, emission frames, durations and the actual
            # batch execution on the materialized hypothesis.
            results.append(Transcript(row.text, (row,), info, row.execution))
        return tuple(results) if batch else results[0]

    return Endpoint(call, validate=validate)


def _validate_stream(*, task, language=None):
    _language(language, False)


def _stream(model, chunks, *, task, language=None):
    if isinstance(chunks, (str, Path, bytes, bytearray, memoryview)):
        raise ValueError("supply an iterable of individual PCM packets")
    with model.open_stream(language=language) as session:
        for packet in chunks:
            yield session.push(packet)
        yield session.finish()


def endpoints(family, routes):
    return {(task, mode): (Endpoint(_stream, "native", validate=_validate_stream)
                           if mode == "stream" else _recording(family, mode == "batch"))
            for task, mode in routes}


def _command(args, catalog):
    from . import run

    options = {k: v for k, v in vars(args).items()
               if k not in ("source", "audio", "family", "action") and v is not None}
    call = {key: options.pop(key) for key in ("language", "target_language", "pnc", "max_new_tokens")
            if key in options}
    result = run(args.family, args.source, args.audio, task=args.action, catalog=catalog,
                 model_options=options, **call)
    row = result.segments[0]
    return dict(text=result.text, **asdict(result.info), execution=asdict(result.execution),
                ids=row.y_sequence, frames=row.timestamp, durations=row.duration,
                prompt_ids=row.prompt_ids, decisions=row.decisions)


def commands(family, routes, add_common):
    def arguments(parser, task):
        add_common(parser, family)
        parser.add_argument("audio", type=Path, help="one local mono PCM16 WAV file")
        if family != "parakeet":
            parser.add_argument("--language", required=family == "canary")
        if family == "canary":
            from argparse import BooleanOptionalAction
            parser.add_argument("--pnc", action=BooleanOptionalAction, default=None)
            parser.add_argument("--max-new-tokens", type=int)
            if task == "translate":
                parser.add_argument("--target-language", required=True)

    return {task: TaskCommand(arguments, _command) for task, mode in routes if mode == "single"}
