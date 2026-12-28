"""Compare raw features and complete encoder inputs with an isolated upstream installation."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

# Keep the two same-named packages in different interpreters. Cross the
# boundary with generated PCM and numeric arrays, never model objects.
REFERENCE = """
from importlib.metadata import version
from io import BytesIO
import sys
import numpy as np
from faster_whisper.feature_extractor import FeatureExtractor
from faster_whisper.audio import pad_or_trim

source = np.load(BytesIO(sys.stdin.buffer.read()), allow_pickle=False)
result = dict(upstream=version("faster-whisper"), numpy=np.__version__)
for bins in (80, 128):
    extractor = FeatureExtractor(feature_size=bins)
    wave = np.sin(np.arange(19451) * .161).astype(np.float32)
    for pad in (0, 1, 159, 160, 320):
        result[str(bins) + "_float_" + str(pad)] = extractor(wave, padding=pad)
    for key in source.files:
        features = extractor(source[key].astype(np.float32) / 32768.)
        name = str(bins) + "_" + key
        result[name] = features
        result[name + "_detect"] = pad_or_trim(features)
        for i in range(0, features.shape[1] - 1, 3000):
            result[name + "_" + str(i)] = pad_or_trim(features[:, i:-1])
out = BytesIO()
np.savez(out, **result)
sys.stdout.buffer.write(out.getvalue())
"""


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-python", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "app"))
    import av_paths
    from audio.vad import segments
    from models.whisper.features import MelWindows
    from faster_whisper.feature_extractor import FeatureExtractor
    from transformers import WhisperFeatureExtractor

    rng = np.random.default_rng(127)
    vectors = {str(n): rng.integers(-32768, 32768, n, dtype=np.int16)
               for n in (320, 15999, 16000, 16111, 473453, 480000, 480321, 976537)}
    vectors["silence"] = np.zeros(36000, np.int16)
    vectors["976537"][:480000] //= 128  # Quiet first window, loud second window.
    voice = np.zeros(64000, dtype=np.int16)
    tone = np.rint(10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
    voice[3200:19200] = voice[41500:57500] = tone
    raw = voice.astype("<i2").tobytes()
    intervals = segments(raw, True, dict(min_silence_duration_ms=300, speech_pad_ms=50))
    assert len(intervals) == 2
    for i, (start, end) in enumerate(intervals):
        vectors[f"vad{i}"] = voice[start:end]
    data = BytesIO()
    np.savez(data, **vectors)
    result = subprocess.run([str(args.upstream_python.absolute()), "-B", "-I", "-c", REFERENCE],
                            input=data.getvalue(), stdout=subprocess.PIPE, check=True)
    expected = np.load(BytesIO(result.stdout), allow_pickle=False)
    report = dict(faster_whisper=str(expected["upstream"]), upstream_numpy=str(expected["numpy"]),
                  numpy=np.__version__, sample_lengths=[len(x) for x in vectors.values()])
    for bins in (80, 128):
        diffs = []
        fe = WhisperFeatureExtractor(feature_size=bins)

        def compare(actual, key):
            ref = expected[f"{bins}_{key}"]
            assert ref.shape == actual.shape and ref.dtype == actual.dtype == np.float32
            gap = np.abs(actual - ref)
            diffs.append(float(gap.max()))
            np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=0.)

        direct = FeatureExtractor(feature_size=bins)
        wave = np.sin(np.arange(19451) * .161).astype(np.float32)
        for pad in (0, 1, 159, 160, 320):
            compare(direct(wave, padding=pad), f"float_{pad}")
        for name, values in vectors.items():
            src = values.astype("<i2").tobytes()
            windows = MelWindows(fe, src, True)
            compare(windows.features(src), name)
            compare(direct(values.astype(np.float32) / 32768.), name)
            compare(windows.row(0, min(len(values), 480000), detect=True), name + "_detect")
            for i in range(0, len(values) // 160, 3000):
                end = min((i + 3000) * 160, len(values))
                output = windows.row(i * 160, end)
                assert not output[:, end // 160 - i:].any()
                compare(output, name + "_" + str(i))
            if len(values) > 960160:
                assert windows._full is None and np.isfinite(windows._peak)
        selected = MelWindows(fe, raw, False)
        for i, (start, end) in enumerate(intervals):
            compare(selected.row(start, end), f"vad{i}_0")
        report[bins] = dict(comparisons=len(diffs), max_absolute_error=max(diffs))
    print(json.dumps(report))


if __name__ == "__main__":
    run()
