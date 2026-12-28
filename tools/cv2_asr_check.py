"""Local CPU readback with pinned Whisper small, NaijaVox or KhayaAI. Never condition on the reference."""
import argparse
from array import array
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts_quality import tokens
from evaluation.wer import distance
from models.cosyvoice2.requests import decode_request


REPOSITORY = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
FILES = """added_tokens.json config.json generation_config.json merges.txt model.safetensors
normalizer.json preprocessor_config.json special_tokens_map.json tokenizer.json
tokenizer_config.json vocab.json""".split()
# SHA-256 of the canonical filename -> SHA-256 map, including all processor settings.
SNAPSHOT = "a94389113c434b23868e22124b50d45dacc7e273aad5a1d80585b4f5693b6449"
UNITS = {"zh": "char", "ja": "char", "ko": "char", "en": "word"}


def verify(directory):
    path = Path(directory).absolute()
    if (path.resolve(strict=True) != path or not path.is_dir()
            or {p.name for p in path.iterdir()} != set(FILES)):
        raise ValueError("provide the standalone 11-file Whisper small directory")
    pins = {}
    for name in FILES:
        file = path / name
        if file.is_symlink() or not file.is_file():
            raise ValueError("ASR model files must be regular local files")
        with file.open("rb") as stream:
            pins[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT:
        raise ValueError("ASR snapshot digest mismatch")
    return path


class LocalWhisper:
    def __init__(self, directory):
        root = verify(directory)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1")
        import torch
        import transformers
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(1)
        self.processor = WhisperProcessor.from_pretrained(root, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            root, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
        ).cpu().eval()
        # Supply only the language and transcription task. Never pass the target sentence.
        self.model.config.forced_decoder_ids = self.model.generation_config.forced_decoder_ids = None
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    def __call__(self, pcm, language):
        import numpy as np
        import torch
        from torchaudio.functional import resample

        with torch.inference_mode():
            x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32")) / 32768
            x = resample(x, 24000, 16000)
            long = len(x) > 30 * 16000
            features = self.processor.feature_extractor(
                x.numpy(), sampling_rate=16000, truncation=False, return_attention_mask=True,
                padding="longest" if long else "max_length", return_tensors="pt")
            ids = self.model.generate(
                features.input_features, attention_mask=features.attention_mask,
                language=language, task="transcribe", return_timestamps=long,
                condition_on_prev_tokens=False, temperature=0., do_sample=False, num_beams=1)
            return self.processor.batch_decode(ids, skip_special_tokens=True)[0]


def _pcm(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing local WAV")
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 24000):
            raise ValueError("expected 24 kHz mono PCM16")
        n = wav.getnframes()
        data = wav.readframes(n)
        if not n or len(data) != 2*n:
            raise ValueError("empty or truncated WAV")
        return data


def _jobs(path, units=UNITS):
    jobs, seen = [], set()
    with path.open("rb") as source:
        for i, line in enumerate(source, 1):
            try:
                row = decode_request(line)
                name, lang = row["id"], row["language"]
                if not isinstance(name, str) or not name.strip() or name in seen:
                    raise ValueError("duplicate or invalid ID")
                seen.add(name)
                if row.get("unit", units[lang]) != units[lang]:
                    raise ValueError("incorrect scoring unit")
                reference = tokens(row["reference"], units[lang])
                if not reference:
                    raise ValueError("empty reference")
                sides = ("candidate", "baseline") if "baseline" in row else ("candidate",)
                paths = {k: path.parent / row[k]["wav"] for k in sides}
                if jobs and jobs[0][2].keys() != paths.keys():
                    raise ValueError("incomplete pair")
                jobs.append((lang, reference, paths))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"invalid ASR manifest row {i}") from exc
    if not jobs:
        raise ValueError("empty ASR manifest")
    return jobs


def _rate_review(pcm, lang, hyp, recognize):
    """One blind re-read of unusually slow or fast English or Pidgin transcripts."""
    seconds = len(pcm) / 48000
    if not 4 <= seconds <= 30 or seconds <= len(hyp) <= 8 * seconds:
        return None
    samples = array("h", pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    frames = len(samples) // 480
    region = range(int(frames * .35), int(frames * .65))
    quiet = min(region, key=lambda i: sum(v*v for v in samples[480*i:480*(i+1)]))
    cut = (quiet * 480 + 240) * 2
    halves = (pcm[:cut], pcm[cut:])
    return tokens(" ".join(recognize(part, lang).strip() for part in halves), "word")


def evaluate(manifest, recognize, *, max_cer=None, max_wer=None, max_regression_pp=None, zh_t2s=None,
             review_word_rate=False):
    units = getattr(type(recognize), "units", UNITS)
    jobs = _jobs(Path(manifest), units)
    limits = {"char": max_cer, "word": max_wer}
    for unit, limit in limits.items():
        if limit is not None and (not math.isfinite(limit) or limit < 0
                                  or not any(units[job[0]] == unit for job in jobs)):
            raise ValueError("invalid limit or missing scoring unit: " + unit)
    if max_regression_pp is not None and (not math.isfinite(max_regression_pp) or "baseline" not in jobs[0][2]):
        raise ValueError("paired scores required for regression limit")
    groups = defaultdict(lambda: defaultdict(Counter))
    for i, (lang, ref, paths) in enumerate(jobs, 1):
        for side, path in paths.items():
            try:
                pcm = _pcm(path)
                hyp = tokens(recognize(pcm, lang), units[lang])
                review = review_word_rate and lang in ("en", "pcm")
                split = _rate_review(pcm, lang, hyp, recognize) if review else None
            except (OSError, ValueError, RuntimeError, EOFError, wave.Error) as exc:
                raise ValueError(f"cannot reread {side} WAV at row {i}") from exc
            errors = distance(ref, hyp)
            groups[lang][side].update(clips=1, audio_s=len(pcm)/48000, units=len(ref),
                                      errors=errors, hypothesis_units=len(hyp),
                                      empty_hypotheses=int(not hyp))
            if review:
                groups[lang][side].update(rate_splits=int(split is not None),
                                          review_errors=errors if split is None else distance(ref, split))
            if lang == "zh" and zh_t2s is not None:
                simple = zh_t2s(ref)
                groups[lang][side].update(t2s_units=len(simple), t2s_errors=distance(simple, zh_t2s(hyp)))
    results = {}
    for lang, sources in groups.items():
        unit = units[lang]
        metric = "cer" if unit == "char" else "wer"
        for counters in sources.values():
            counters[metric] = counters["errors"] / counters["units"]
            if "review_errors" in counters:
                counters["review_wer"] = counters["review_errors"] / counters["units"]
            if "t2s_units" in counters:
                counters["t2s_cer"] = counters["t2s_errors"] / counters["t2s_units"]
        rate = sources["candidate"][metric]
        failed = [metric] if limits[unit] is not None and rate > limits[unit] else []
        result = dict(sources, unit=unit, failed_checks=failed)
        if "baseline" in sources:
            result["regression_pp"] = 100*(rate - sources["baseline"][metric])
            if max_regression_pp is not None and result["regression_pp"] > max_regression_pp:
                failed.append("regression_pp")
        results[lang] = result
    return {"groups": results, "clips": len(jobs), "metric_scope": "asr_only", "quality_approved": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--recognizer", choices=("whisper-small", "naijavox", "khaya"), default="whisper-small")
    parser.add_argument("--max-cer", type=float, help="gate each included zh, ja and ko group independently")
    parser.add_argument("--max-wer", type=float, help="gate each included word-scored language")
    parser.add_argument("--max-regression-pp", type=float)
    parser.add_argument("--review-word-rate", action="store_true",
                        help="also split unusually sparse or dense en/pcm readbacks once, keeping raw thresholds")
    parser.add_argument("--zh-opencc", action="store_true",
                        help="also measure Chinese CER after OpenCC t2s, keeping raw thresholds")
    opts = parser.parse_args(argv)
    limits = dict(max_cer=opts.max_cer, max_wer=opts.max_wer, max_regression_pp=opts.max_regression_pp)
    try:
        start = perf_counter()
        zh_t2s = None
        if opts.zh_opencc:
            from importlib.metadata import version
            from opencc import OpenCC
            zh_t2s = OpenCC("t2s").convert
        if opts.recognizer == "naijavox":
            from tools.cv2_naija import NaijaVox
            model = NaijaVox(opts.model_dir)
            identity = model.identity
        elif opts.recognizer == "khaya":
            from tools.cv2_khaya import Khaya
            model = Khaya(opts.model_dir)
            identity = model.identity
        else:
            model = LocalWhisper(opts.model_dir)
            identity = dict(model=REPOSITORY, revision=REVISION, snapshot_sha256=SNAPSHOT)
        if zh_t2s is not None:
            model.versions["opencc-python-reimplemented"] = version("opencc-python-reimplemented")
        loaded = perf_counter()
        report = evaluate(opts.manifest, model, zh_t2s=zh_t2s, review_word_rate=opts.review_word_rate, **limits)
        report.update(**identity, device="cpu",
                      versions=model.versions, thresholds=limits, load_s=loaded-start,
                      evaluation_s=perf_counter()-loaded)
        if opts.recognizer in ("naijavox", "khaya"):
            report["asr_windows"] = model.parts
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, ImportError, RuntimeError) as exc:
        parser.error("ASR initialization or input error: " + type(exc).__name__)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(any(group["failed_checks"] for group in report["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
