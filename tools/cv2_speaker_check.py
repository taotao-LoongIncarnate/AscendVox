"""Score prompt similarity on the CPU with a pinned, independent WeSpeaker ONNX encoder."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts_quality import cosine
from models.cosyvoice2.requests import decode_request


MODEL = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
ONNX_SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
ONNX_BYTES = 26_530_309
RATE = 16_000


def _read(path, limit):
    """Use the same validated bytes for inference. Reject links and non-regular inputs."""
    path = Path(path)
    if path.resolve(strict=True) != Path(os.path.abspath(path)) or not path.is_file():
        raise ValueError("expected a regular local file")
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("invalid file type or size")
        data = f.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("file changed while reading")
    return data


def verify(path):
    data = _read(path, ONNX_BYTES)
    if len(data) != ONNX_BYTES or hashlib.sha256(data).hexdigest() != ONNX_SHA256:
        raise ValueError("unexpected speaker model digest")
    return data


def _wav_bytes(path):
    # libsndfile can silently shorten an incomplete file. Check RIFF before decoding.
    data = _read(path, 32 << 20)
    if (len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or struct.unpack_from("<I", data, 4)[0] != len(data)-8):
        raise ValueError("missing or truncated RIFF WAV")
    i, size = 12, None
    while i + 8 <= len(data):
        tag, n = struct.unpack_from("<4sI", data, i)
        i += 8 + n + n % 2
        if tag == b"data":
            if size is not None:
                raise ValueError("duplicate WAV data")
            size = n
    if i != len(data) or not size:
        raise ValueError("empty or truncated WAV data")
    return data, size


class WeSpeaker:
    """One CPU session. The model directory is never placed on the import path."""
    def __init__(self, onnx):
        data = verify(onnx)
        import numpy
        import onnxruntime as ort
        import soundfile
        import torch
        import torchaudio

        torch.set_num_threads(1)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])
        self.versions = {m.__name__: m.__version__ for m in (torch, torchaudio, ort, numpy, soundfile)}

    @staticmethod
    @lru_cache(maxsize=4)
    def _resampler(rate):
        from torchaudio.transforms import Resample
        if (rate // math.gcd(rate, RATE)) * (RATE // math.gcd(rate, RATE)) > 1_000_000:
            raise ValueError("unsupported resampling ratio")
        return Resample(rate, RATE)

    def read(self, path, generated):
        import soundfile
        import torch

        raw, size = _wav_bytes(path)
        with soundfile.SoundFile(io.BytesIO(raw)) as audio:
            rate, channels, frames = audio.samplerate, audio.channels, len(audio)
            width = {"PCM_16": 2, "PCM_24": 3, "PCM_32": 4, "FLOAT": 4}.get(audio.subtype)
            if (audio.format not in ("WAV", "WAVEX") or width is None or channels not in (1, 2)
                    or not 8000 <= rate <= 96000 or size != width * frames * channels
                    or not .5 <= frames/rate <= (300 if generated else 30)):
                raise ValueError("invalid WAV format, size or duration")
            if generated and (rate, channels, audio.subtype) != (24000, 1, "PCM_16"):
                raise ValueError("generated audio must be mono 24 kHz PCM16")
            values = torch.from_numpy(audio.read(dtype="float32", always_2d=True))
        if values.shape != (frames, channels) or not torch.isfinite(values).all() or values.abs().max() > 1:
            raise ValueError("invalid samples")
        x = values.mean(1) * 32768
        if rate != RATE:
            # Filtering a constant waveform can introduce transients at the padded edges.
            if self.quiet(x):
                raise ValueError("silent or constant WAV")
            x = self._resampler(rate)(x)
        if self.quiet(x):
            raise ValueError("silent or constant WAV")
        return x, hashlib.sha256(x.contiguous().numpy()).digest()

    @staticmethod
    def quiet(x):
        # A DC offset alone is not evidence of a speaker.
        return float(x.std(unbiased=False)) < 32768 * 10 ** (-65/20)

    def __call__(self, signal):
        import torch
        from torchaudio.compliance.kaldi import fbank

        with torch.inference_mode():
            x = fbank(signal[None], sample_frequency=RATE, num_mel_bins=80, frame_length=25,
                      frame_shift=10, dither=0., window_type="hamming")
            features = (x - x.mean(0)).unsqueeze(0).numpy()
            vector = self.session.run(["embs"], {"feats": features})[0]
        if vector.shape != (1, 256):
            raise ValueError("invalid speaker embedding")
        return vector[0].tolist()


def _jobs(manifest):
    seen, jobs, layout = set(), [], None
    for i, line in enumerate(_read(manifest, 8 << 20).splitlines(), 1):
        try:
            row = decode_request(line)
            name, lang = row["id"], row["language"]
            if (not isinstance(name, str) or not name.strip() or name in seen or not isinstance(lang, str)
                    or not re.fullmatch("[a-z]{2,3}(?:-[a-zA-Z0-9]{2,8}){0,2}", lang)):
                raise ValueError
            seen.add(name)
            sides = ("candidate", "baseline") if "baseline" in row else ("candidate",)
            prompts = ("prompt_wav", "control_prompt_wav") if "control_prompt_wav" in row else ("prompt_wav",)
            if layout is not None and layout != (sides, prompts):
                raise ValueError
            layout = sides, prompts
            if "prompt_embedding" in row or any("embedding" in row[k] for k in sides):
                raise ValueError
            jobs.append((lang, [manifest.parent / row[k] for k in prompts],
                         {k: manifest.parent / row[k]["wav"] for k in sides}))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ValueError(f"invalid or incomplete speaker manifest at row {i}") from None
    if not jobs:
        raise ValueError("empty speaker manifest")
    return jobs


def _windows(encoder, x, prompt, control, seconds):
    """Partition a long clip into near-equal windows. Leave quiet windows unscored."""
    count = len(x) // (seconds * RATE) if seconds else 0
    if count < 2:
        return []
    values = []
    for i in range(count):
        part = x[i*len(x)//count:(i+1)*len(x)//count]
        if encoder.quiet(part):
            values.append(None)
        else:
            vector = encoder(part)
            score = cosine(prompt, vector)
            values.append((score, score - cosine(control, vector) if control is not None else None))
    return values


def _summary(items):
    scores = [v["score"] for v in items]
    summary = dict(clips=len(items), unique_audio=len({v["digest"] for v in items}),
                   short_clips=sum(v["seconds"] < 2 for v in items),
                   audio_s=math.fsum(v["seconds"] for v in items),
                   mean_cosine=math.fsum(scores)/len(scores), min_cosine=min(scores))
    if "control" in items[0]:
        gaps = [v["score"] - v["control"] for v in items]
        summary.update(mean_control_cosine=math.fsum(v["control"] for v in items)/len(items),
                       mean_margin=math.fsum(gaps)/len(gaps), min_margin=min(gaps),
                       control_at_least_as_close=sum(g <= 0 for g in gaps))
    groups = [v["windows"] for v in items if v["windows"]]
    windows = [[s[0] for s in values if s is not None] for values in groups]
    if "control" in items[0]:
        margins = [s[1] for values in groups for s in values if s is not None]
        summary.update(min_window_margin=min(margins, default=None),
                       windows_control_at_least_as_close=sum(v <= 0 for v in margins))
    summary.update(windowed_clips=len(groups), scored_windows=sum(map(len, windows)),
                   quiet_windows=sum(map(len, groups)) - sum(map(len, windows)),
                   min_window_cosine=min((s for group in windows for s in group), default=None),
                   max_within_clip_range=max((max(s) - min(s) for s in windows if len(s) > 1), default=None))
    return summary


def evaluate(manifest, encoder, *, min_cosine=None, min_margin=None, max_regression=None,
             window_s=3, min_window_cosine=None, min_window_margin=None):
    jobs = _jobs(Path(manifest))
    check_windows = min_window_cosine is not None or min_window_margin is not None
    if (type(window_s) is not int or not 0 <= window_s <= 30 or window_s == 1
            or (check_windows and not window_s)
            or any(v is not None and (type(v) not in (int, float) or not low <= v <= high)
                   for v, low, high in ((min_cosine, -1, 1), (min_margin, -2, 2), (max_regression, 0, 2),
                                        (min_window_cosine, -1, 1), (min_window_margin, -2, 2)))):
        raise ValueError("invalid speaker limits or window length")
    if (min_margin is not None or min_window_margin is not None) and len(jobs[0][1]) != 2:
        raise ValueError("margin needs a control prompt on every row")
    if max_regression is not None and "baseline" not in jobs[0][2]:
        raise ValueError("regression needs a paired baseline on every row")

    @lru_cache(maxsize=64)
    def prompt(path):
        signal, digest = encoder.read(path, False)
        return encoder(signal), digest

    groups, prompts = defaultdict(lambda: defaultdict(list)), set()
    for i, (lang, refs, files) in enumerate(jobs, 1):
        try:
            target, identity = prompt(refs[0])
            prompts.add(identity)
            control, other = prompt(refs[1]) if len(refs) == 2 else (None, None)
            if identity == other:
                raise ValueError
            for side, path in files.items():
                x, digest = encoder.read(path, True)
                if digest in (identity, other):
                    raise ValueError
                vector = encoder(x)
                result = dict(seconds=len(x)/RATE, digest=digest, score=cosine(target, vector),
                              windows=_windows(encoder, x, target, control, window_s))
                if control is not None:
                    result["control"] = cosine(control, vector)
                groups[lang][side].append(result)
        except Exception:
            raise ValueError(f"invalid prompt, audio or encoder result at row {i}") from None
    results = {}
    for language, sides in groups.items():
        result = {key: _summary(items) for key, items in sides.items()}
        candidate = result["candidate"]
        failures = []
        if check_windows:
            if candidate["windowed_clips"] != candidate["clips"]:
                raise ValueError("window limits require at least two windows on every candidate")
            if candidate["quiet_windows"]:
                failures.append("quiet_windows")
        for key, limit in (("min_cosine", min_cosine), ("min_margin", min_margin),
                           ("min_window_cosine", min_window_cosine), ("min_window_margin", min_window_margin)):
            if limit is not None and (candidate[key] is None or candidate[key] < limit):
                failures.append(key)
        if "baseline" in sides:
            losses = [b["score"] - c["score"] for b, c in zip(sides["baseline"], sides["candidate"], strict=True)]
            result.update(mean_paired_delta=-math.fsum(losses)/len(losses), worst_regression=max(losses))
            if max_regression is not None and max(losses) > max_regression:
                failures.append("max_regression")
        results[language] = dict(result, failed_checks=failures)
    return dict(clips=len(jobs), distinct_prompt_audio=len(prompts), groups=results,
                metric_scope="speaker_similarity_only", quality_approved=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", required=True, type=Path, help="local voxceleb_resnet34_LM.onnx")
    parser.add_argument("--min-cosine", type=float)
    parser.add_argument("--min-margin", type=float, help="minimum target minus control cosine per clip")
    parser.add_argument("--min-window-cosine", type=float, help="long clips only, check every candidate window")
    parser.add_argument("--min-window-margin", type=float, help="long clips only, check window target minus control")
    parser.add_argument("--max-regression", type=float, help="maximum baseline minus candidate per pair")
    parser.add_argument("--window-s", type=int, default=3, help="minimum window size in seconds, 2..30 or 0 to disable")
    args = parser.parse_args(argv)
    limits = dict(min_cosine=args.min_cosine, min_margin=args.min_margin, max_regression=args.max_regression,
                  min_window_cosine=args.min_window_cosine, min_window_margin=args.min_window_margin)
    start = perf_counter()
    try:
        model = WeSpeaker(args.model)
        loaded = perf_counter()
        report = evaluate(args.manifest, model, window_s=args.window_s, **limits)
    except ValueError as exc:
        parser.error(str(exc))
    except Exception as exc:
        parser.error("speaker model or input error: " + type(exc).__name__)
    report.update(model=MODEL, revision=REVISION, onnx_sha256=ONNX_SHA256, device="cpu",
                  versions=model.versions, thresholds=limits, window_s=args.window_s,
                  load_s=loaded-start, evaluation_s=perf_counter()-loaded)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(group["failed_checks"] for group in report["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
