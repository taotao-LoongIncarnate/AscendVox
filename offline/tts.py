"""Preflight a CosyVoice 2 JSONL order and publish complete, numbered PCM WAVs."""
from contextlib import closing, contextmanager, nullcontext
import os
from pathlib import Path
import stat
import sys
from time import perf_counter_ns
import wave

from core.batching import order
from models.cosyvoice2 import SpeechTokenLimit
from models.cosyvoice2.requests import parse_request
from models.cosyvoice2.token_cache import OfflineTokens
from offline.tts_order import MAX_ROW_BYTES, _lines, dispatch, read_order, receipt


@contextmanager
def output_directory(directory):
    """Create the final component only. Walk once without following links, then use dir_fd."""
    path = Path(directory).absolute()
    if (path.anchor != "/" or not path.name or ".." in path.parts
            or path.is_relative_to(Path(__file__).resolve().parents[1])):
        raise ValueError("unsafe_output_directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        os.mkdir(path.name, 0o700, dir_fd=parent)
        out = os.open(path.name, flags, dir_fd=parent)
        try:
            info = os.fstat(out)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise ValueError("untrusted_output_directory")
            yield out
            if not os.path.samestat(info, path.stat(follow_symlinks=False)):
                raise OSError("output_directory_changed")
        finally:
            os.close(out)
    finally:
        os.close(parent)


def _read(path, voices):
    rows, tasks = read_order(path, lambda line: parse_request(line, voices))
    # Input characters are a duration proxy. Preserve original indices and stable ties.
    return rows, order(tasks, "duration", length=lambda item: len(item[1]["text"]),
                       rank=None, limits=())


def _decode_order(tasks, workers):
    """Start distinct decodes before another voice waits on the same text.

    This only predicts work. OfflineTokens still checks the model and the
    actual token IDs of each segment before sharing anything.
    """
    groups = {}
    for row, args in tasks:
        if args["seed"] is None or args["mode"] == "zero_shot":
            key = (row["index"],)
        else:
            key = (args["mode"], args["text"], args.get("text_language", "auto"),
                   args["seed"], args["instruct_text"])
        groups.setdefault(key, []).append((row, args))
    if len(groups) == len(tasks):
        return tasks

    # Keep followers close to their first voice in the bounded token cache.
    width = min(workers, 32)
    batches = list(groups.values())
    result = []
    for start in range(0, len(batches), width):
        block = batches[start:start + width]
        result.extend(group[0] for group in block)
        result.extend(item for group in block for item in group[1:])
    return result


class _InvalidPCM(Exception):
    pass


def _owned(directory, name, identity):
    try:
        return os.path.samestat(identity, os.stat(name, dir_fd=directory, follow_symlinks=False))
    except FileNotFoundError:
        return False


@contextmanager
def staged_wav(directory, index, rate):
    """Yield a WAV writer and expose the numbered file only on normal completion."""
    if type(index) is not int or index < 0:
        raise ValueError("invalid_output_index")
    name = f"{index:06d}.wav"
    part = "." + name + ".part"
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    identity = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as output, wave.open(output, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            yield name, wav
            if not wav.tell():
                raise _InvalidPCM
        # Publish only after generator close, WAV header fixup and file close. Never replace.
        if not _owned(directory, part, identity):
            raise OSError("staging_file_changed")
        os.link(part, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        if not _owned(directory, name, identity):
            raise OSError("published_file_changed")
    finally:
        if _owned(directory, part, identity):
            os.unlink(part, dir_fd=directory)


class _RetryEOS(Exception):
    """Only a token limit from starting or advancing the synthesizer may retry."""


def _packets(model, row, args):
    row["attempts"] += 1
    chunks = None
    try:
        chunks = model.synthesize(**args)
        for packet in chunks:
            yield packet
    except SpeechTokenLimit:
        row["eos_failures"] += 1
        raise _RetryEOS from None
    finally:
        if chunks is not None:
            chunks.close()


def _publish(model, row, args, directory, eos_retries):
    for attempt in range(eos_retries + 1):
        try:
            with staged_wav(directory, row["index"], model.sample_rate) as (name, wav):
                with closing(_packets(model, row, args)) as chunks:
                    for packet in chunks:
                        if not isinstance(packet, bytes) or not packet or len(packet) % 2:
                            raise _InvalidPCM
                        wav.writeframesraw(packet)
                frames = wav.tell()
        except _RetryEOS:
            # The old stream, WAV and staging file have all been closed and
            # discarded. Start a complete row, including any earlier segments.
            if attempt == eos_retries:
                row["error"] = "SpeechTokenLimit"
                return
            if args["seed"] is not None:
                args = dict(args, seed=(args["seed"] + 1) % (2**63))
        else:
            row.update(file=name, frames=frames, ok=True, error=None)
            return


def _execute(model, tasks, directory, workers, eos_retries, tokens):
    def submit(row, args):
        try:
            with tokens.activate() if tokens is not None and args["seed"] is not None else nullcontext():
                _publish(model, row, args, directory, eos_retries)
        except _InvalidPCM:
            row["error"] = "invalid_pcm"
        except (Exception, GeneratorExit, SystemExit) as exc:
            # Backends may include private input in exception messages.
            row["error"] = type(exc).__name__

    dispatch(tasks, workers, submit)


def run_orders(model, requests_path, output_dir, *, workers=1, price_per_hour=None, eos_retries=0,
               reuse_speech_tokens=False):
    """Process independent rows, reporting failures alongside successful outputs in input order."""
    start = perf_counter_ns()
    if type(reuse_speech_tokens) is not bool:
        raise ValueError("invalid_reuse_speech_tokens")
    if type(workers) is not int or workers < 1:
        raise ValueError("invalid_workers")
    if type(eos_retries) is not int or not 0 <= eos_retries <= 3:
        raise ValueError("invalid_eos_retries")
    if price_per_hour is not None and (type(price_per_hour) not in (float, int)
                                       or not 0 <= price_per_hour <= sys.float_info.max):
        raise ValueError("invalid_price")
    if model.sample_rate != 24000:
        raise ValueError("expected_24khz")
    rows, tasks = _read(requests_path, frozenset(model.list_available_spks()))
    if reuse_speech_tokens and workers > 1:
        tasks = _decode_order(tasks, workers)
    planned = perf_counter_ns()
    tokens = OfflineTokens() if reuse_speech_tokens else None
    with output_directory(output_dir) as directory:
        _execute(model, tasks, directory, workers, eos_retries, tokens)
    wall = (perf_counter_ns() - start) / 1e9
    return receipt(rows, workers, model.sample_rate, (planned-start)/1e9, wall, price_per_hour,
                   schema="tts-offline-v1", eos_retries=eos_retries,
                   **({"speech_tokens": tokens.stats()} if tokens is not None else {}))
