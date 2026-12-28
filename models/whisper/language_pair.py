"""Optional acoustic labels and explicitly selected closed-set prompt routing."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re

from .shape import canonical, decode, identity, require

_METHOD = "whisper-pair-centered-log-lda-v1"
_CLOSED = "whisper-pair-centered-log-lda-closed-v1"
_MAX_BYTES = 64 << 10
_MAX_ROWS = 4096
_MIN_CLASS = 8


def binding(model, padding):
    require(padding in ("waveform", "faster_whisper"), "unsupported language feature padding")
    require(not model.calibration and model.is_multilingual, "use an unquantized multilingual registration")
    codes = sorted(model.supported_languages)
    require(2 <= len(codes) <= 256 and len(set(codes)) == len(codes), "invalid language inventory")
    return dict(model_id=model.model_id, device=model.device, compute_type=model.compute_type,
                layout=(model._ctx.plan.get("sdk_npu_layout") or {}).get("layout"),
                languages=codes, feature_padding=padding)


def vector(rank, codes):
    """A common probability offset must not influence a classifier."""
    require(isinstance(rank, (list, tuple)) and len(rank) == len(codes)
            and all(isinstance(item, (list, tuple)) and len(item) == 2 and type(item[0]) is str
                    and type(item[1]) in (float, int) and 0 <= item[1] <= 1 for item in rank),
            "invalid language posterior")
    row = dict(rank)
    require(sorted(row) == list(codes) and abs(math.fsum(row.values()) - 1.) <= 1e-5
            and all(a[1] >= b[1] for a, b in zip(rank, rank[1:])), "incomplete or unsorted language posterior")
    values = [math.log(max(row[k], 1e-30)) for k in codes]
    center = math.fsum(values) / len(values)
    return [v - center for v in values]


def _pair(pair, codes):
    require(isinstance(pair, (tuple, list)) and len(pair) == 2 and pair[0] != pair[1]
            and all(lang in codes for lang in pair), "select two distinct registered languages")
    return tuple(pair)


def _method(closed_set):
    require(type(closed_set) is bool, "closed_set must be a boolean")
    return _CLOSED if closed_set else _METHOD


def _candidate(rank, pair, closed_set):
    # Preserve the ordinary top choice for label-only profiles. For a known
    # pair the higher in-pair posterior breaks an exact discriminant tie.
    return next(k for k, _ in rank if k in pair) if closed_set else rank[0][0]


def _fit(contract, pair, rows, *, closed_set=False):
    """Equal-prior discriminant with an identity ridge on within-class scatter."""
    import numpy as np
    codes = contract["languages"]
    a, b = _pair(pair, codes)
    samples, targets, keys, raw = [], [], set(), []
    for label, rank, key in rows:
        require(len(samples) < _MAX_ROWS, "too many language calibration clips")
        require(label in (a, b) and key not in keys, "unexpected class or repeated calibration PCM")
        keys.add(key)
        samples.append(vector(rank, codes))
        raw.append((rank[0][0], _candidate(rank, pair, closed_set)))
        targets.append(label)
    counts = Counter(targets)
    require(min(counts[a], counts[b]) >= _MIN_CLASS, "supply at least eight unique recordings per language")
    x = np.asarray(samples, dtype=np.float64)
    side = np.asarray(targets) == b
    left, right = x[~side].mean(0), x[side].mean(0)
    residual = x - np.where(side[:, None], right, left)
    direction = np.linalg.solve(residual.T @ residual + np.eye(x.shape[1]), right - left)
    scale = float(direction @ (right - left))
    require(math.isfinite(scale) and scale > 1e-10, "indistinguishable language centroids")
    weights = (direction * (2. / scale)).tolist()
    midpoint = ((left + right) * .5).tolist()
    require(_finite(weights, len(codes)) and _finite(midpoint, len(codes)), "invalid language discriminant")
    before, after = Counter(), Counter()
    for label, sample, (code, candidate) in zip(targets, samples, raw, strict=True):
        predicted, _ = _select(candidate, sample, (a, b), weights, midpoint)
        before[label] += code != label
        after[label] += predicted != label
    require(after.total() < before.total() and all(20 * after[k] <= counts[k] for k in (a, b)),
            "no reliable training improvement, check the pair and data")
    return dict(method=_method(closed_set), binding=contract, pair=[a,b], weights=weights, midpoint=midpoint,
                counts=dict(counts), training_errors_before=dict(before), training_errors_after=dict(after))


def _finite(seq, n):
    return (isinstance(seq, list) and len(seq) == n
            and all(type(v) in (int, float) and abs(v) < 1e12 and math.isfinite(v) for v in seq))


def _select(code, sample, pair, weights, midpoint):
    if code not in pair:
        return code, None
    score = math.fsum((v-m)*w for v, m, w in zip(sample, midpoint, weights, strict=True))
    return (code if not score else pair[int(score > 0)]), score


def _waveform(audio):
    import numpy as np
    from audio.decode import pcm16, RATE
    data = pcm16(audio)
    require(320 <= len(data) <= 2 * RATE * 30, "use a single 10 ms to 30 second recording")
    return np.frombuffer(data, dtype="<i2")


def fit(model, pair, recordings, output, padding, *, closed_set=False):
    """Learn only from labeled recordings, no text, original IDs or file paths in the profile."""
    _method(closed_set)
    target = Path(output)
    require(not target.exists() and not target.is_symlink(), "choose a new profile path")
    require(not target.resolve().is_relative_to(Path(model.model_path).resolve()), "keep profiles outside the model")
    contract = binding(model, padding)
    a, b = _pair(pair, contract["languages"])

    def observations():
        seen = set()
        for label, audio in recordings:
            require(label in (a, b) and len(seen) < _MAX_ROWS, "invalid class or too many recordings")
            samples = _waveform(audio)
            key = hashlib.sha256(samples).digest()
            require(key not in seen and samples.min() != samples.max(), "duplicate or constant calibration PCM")
            seen.add(key)
            _, _, rank = model.detect_language(samples, feature_padding=padding)
            yield label, rank, key

    data = _fit(contract, (a, b), observations(), closed_set=closed_set)
    blob = canonical(data)
    require(len(blob) <= _MAX_BYTES, "language profile too large")
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class LanguageDecision:
    """The signed score points toward pair[1]. It is not a probability."""
    language: str
    prompt_language: str
    prompt_probability: float
    pair: tuple[str, str]
    score: float | None


@dataclass(frozen=True)
class ClosedLanguageDecision(LanguageDecision):
    """Prompt probability and the open top score are raw Whisper probabilities."""
    detected_language: str
    detected_probability: float


@dataclass(frozen=True)
class LanguagePair:
    """One registered owner. Default profiles only refine labels."""
    model: object
    pair: tuple[str, str]
    languages: tuple[str, ...]
    weights: tuple[float, ...]
    midpoint: tuple[float, ...]
    padding: str
    closed_set: bool = False

    def _decision(self, code, probability, rank):
        x = vector(rank, self.languages)
        require((code, probability) == tuple(rank[0]), "inconsistent language ranking")
        candidate = _candidate(rank, self.pair, self.closed_set)
        chosen, score = _select(candidate, x, self.pair, self.weights, self.midpoint)
        if self.closed_set:
            return ClosedLanguageDecision(chosen, chosen, dict(rank)[chosen], self.pair, score, code, probability)
        return LanguageDecision(chosen, code, probability, self.pair, score)

    def _detect(self, samples):
        if self.closed_set:
            require(samples.min() != samples.max(), "closed-set routing requires non-constant speech")
        return self._decision(*self.model.detect_language(samples, feature_padding=self.padding))

    def detect_language(self, audio):
        """Return the acoustic decision without executing transcription."""
        return self._detect(_waveform(audio))

    def transcribe(self, audio, **options):
        """Return segments, the actual transcription info and a separate acoustic decision."""
        bound = dict(language=None, multilingual=False, feature_padding=self.padding, vad_filter=False,
                     clip_timestamps="0", chunk_length=None, language_detection_segments=1,
                     language_detection_threshold=.5)
        require(all(k not in options or options[k] == v for k, v in bound.items()),
                "language pairs require automatic single-window detection with the calibrated padding")
        samples = _waveform(audio)
        if self.closed_set:
            decision = self._detect(samples)
            bound["language"] = decision.prompt_language
            rows, info = self.model.transcribe(samples, **{**options, **bound})
            require(info.language == decision.prompt_language, "decoder language differs from selected prompt")
            return rows, info, decision
        rows, info = self.model.transcribe(samples, **{**options, **bound})
        decision = self._decision(info.language, info.language_probability, info.all_language_probs)
        return rows, info, decision

    def stream(self, **options):
        """Use automatic per-window decoding. Each update adds labels for committed rows only."""
        require(not self.closed_set, "closed-set prompt routing supports single recordings only")
        bound = dict(language=None, multilingual=True, language_lock_threshold=None,
                     language_detection_segments=1, language_detection_threshold=.5,
                     condition_on_previous_text=False, feature_padding=self.padding)
        require(all(k not in options or options[k] == v for k, v in bound.items()),
                "language pair streams require independent automatic windows with the calibrated padding")
        stream = self.model.stream(**{**bound, **options})
        stream._language_pair = self
        return stream

    def _stream_labels(self, rows, info, offset, raw):
        import numpy as np
        from audio.decode import RATE
        from .streaming import StreamLabel

        # A timestamp split or a later tail retry can shorten a row. Preserve
        # the original detector's full evidence span, even for a cached endpoint.
        pcm = np.frombuffer(raw, dtype="<i2")
        evidence = offset, offset + len(pcm)
        language = score = None
        if not len(pcm) or pcm.min() == pcm.max():
            status = "constant"
        elif len(pcm) < 2 * RATE:
            status = "short"
        elif any(row.language != info.language for row in rows):
            # The decoder can re-identify language from different encoder
            # states. A label based on the first posterior could mislead.
            status = "language_mismatch"
        else:
            try:
                decision = self._decision(info.language, info.language_probability, info.all_language_probs)
            except ValueError:
                status = "invalid_rank"
            else:
                language, score = decision.language, decision.score
                status = "outside_pair" if score is None else "scored"
        for row in rows:
            yield StreamLabel(row.id, evidence, info.language, info.language_probability,
                              row.language, language, score, status)


def load_pair(model, path, expected, *, closed_set=False):
    p = Path(path)
    require(isinstance(expected, str) and re.fullmatch("[a-f0-9]{64}", expected)
            and p.is_file() and not p.is_symlink(), "supply a regular language profile and its SHA256")
    with p.open("rb") as src:
        blob = src.read(_MAX_BYTES + 1)
    require(len(blob) <= _MAX_BYTES and hashlib.sha256(blob).hexdigest() == expected, "language profile changed")
    obj = decode(blob)
    require(type(obj) is dict and set(obj) == {"method", "binding", "pair", "weights", "midpoint",
            "counts", "training_errors_before", "training_errors_after"} and obj["method"] == _method(closed_set)
            and type(obj["binding"]) is dict, "invalid language profile")
    padding = obj["binding"].get("feature_padding")
    contract = binding(model, padding)
    require(identity(contract) == identity(obj["binding"]), "language profile belongs to a different model or runtime")
    codes = contract["languages"]
    pair = _pair(obj["pair"], codes)
    require(_finite(obj["weights"], len(codes)) and any(obj["weights"]) and _finite(obj["midpoint"], len(codes)),
            "invalid language profile coefficients")
    counts, before, after = (obj[k] for k in ("counts", "training_errors_before", "training_errors_after"))
    require(all(type(m) is dict and set(m) == set(pair) and all(type(v) is int for v in m.values())
                for m in (counts, before, after)) and sum(counts.values()) <= _MAX_ROWS
            and all(_MIN_CLASS <= counts[k] and 0 <= before[k] <= counts[k] and 0 <= 20*after[k] <= counts[k]
                    for k in pair) and sum(after.values()) < sum(before.values()), "invalid training metadata")
    return LanguagePair(model, pair, tuple(codes), tuple(obj["weights"]), tuple(obj["midpoint"]), padding, closed_set)
