"""Synthetic Silero session and exact sample-clock tests. No model or ORT installation."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

if __name__ == "__main__" or "faster_whisper" not in sys.modules:
    root = Path(__file__).resolve().parents[1]
    if "--stage" in sys.argv:
        i = sys.argv.index("--stage")
        root = Path(sys.argv[i + 1]).resolve(strict=True)
        del sys.argv[i:i+2]
    sys.path.insert(0, str(root / "app"))
    import av_paths

from audio import silero
from audio.vad import StreamSegmenter, segments, vad_receipt
from faster_whisper.vad import SileroVadOptions, get_speech_timestamps


class FakeSession:
    """Frame score is encoded in the first sample. Counters expose state reuse."""

    def __init__(self):
        self.seen = []

    def run(self, outputs, tensors):
        x, h, c = (tensors[k] for k in ("input", "h", "c"))
        self.seen.append((x, h.item(0), c.item(0)))
        return x[:, 64].copy(), h + len(x), c + 2 * len(x)


class Silero(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.params = dict(silero_model="local.onnx", min_silence_duration_ms=64, speech_pad_ms=32)

    def test_file_validation_precedes_ort_and_rechecks_after_cache(self):
        with tempfile.TemporaryDirectory() as name, patch.object(silero, "_session") as build:
            f = Path(name) / "vad.onnx"
            for invalid in (None, "https://example.invalid/a.onnx", Path(name), f):
                with self.assertRaises(ValueError):
                    silero.load_model(invalid)
            f.write_bytes(b"small")
            with self.assertRaisesRegex(ValueError, "size"):
                silero.load_model(f)
            f.write_bytes(bytes(silero.SIZE))
            link = f.with_suffix(".link")
            link.symlink_to(f)
            with self.assertRaisesRegex(ValueError, "symlink"):
                silero.load_model(link)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                silero.load_model(f)
            build.assert_not_called()
            with patch.object(silero, "SHA256", hashlib.sha256(bytes(silero.SIZE)).hexdigest()):
                silero.load_model(f)
                build.assert_called_once_with(bytes(silero.SIZE))
                f.write_bytes(b"x" * silero.SIZE)
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    silero.load_model(f)
            self.assertEqual(build.call_count, 1)

    def test_explicit_only_and_no_silent_fallback(self):
        with patch.object(silero, "load_model", side_effect=RuntimeError("no provider")) as load:
            self.assertEqual(segments(bytes(1024)), [])
            self.assertEqual(get_speech_timestamps(np.zeros(1024, np.float32)), [])
            self.assertFalse(list(StreamSegmenter(5., True).push(bytes(4096), final=True)))
            load.assert_not_called()
            for audio in (b"", bytes(1024), b"\x10\0" * 320):
                with self.assertRaisesRegex(RuntimeError, "no provider"):
                    segments(audio, True, self.params)
            with self.assertRaisesRegex(RuntimeError, "no provider"):
                StreamSegmenter(5., True, self.params)
            with self.assertRaises(ValueError):
                segments(b"", False, self.params)
        with patch.object(silero.metadata, "distribution", side_effect=silero.metadata.PackageNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "onnxruntime"):
                silero._session(b"test")

    def test_invalid_options_and_metadata(self):
        with patch.object(silero, "load_model", return_value=self.session):
            for invalid in (dict(window_size_samples=160), dict(speech_pad_ms=2.5),
                            dict(min_silence_at_max_speech=100), dict(use_max_poss_sil_at_max_speech=True),
                            dict(max_speech_duration_s=.05), dict(backend="unknown")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    segments(bytes(200), True, dict(self.params, **invalid))
            opt = SileroVadOptions(max_speech_duration_s=8, **self.params)
            info = vad_receipt(opt)
            self.assertEqual(info.model_sha256, silero.SHA256)
            self.assertEqual(info.provider, "CPUExecutionProvider")
            self.assertEqual(info.threshold, opt.threshold)
            self.assertNotIn(self.params["silero_model"], json.dumps(asdict(info), allow_nan=False))
            with self.assertRaisesRegex(ValueError, "original vad_parameters"):
                segments(bytes(200), True, info)

    def test_untrusted_runtime_and_graph_mismatch(self):
        with tempfile.TemporaryDirectory() as name:
            expected = Path(name) / "onnxruntime" / "__init__.py"
            expected.parent.mkdir()
            expected.touch()
            dist = SimpleNamespace(version=silero.VERSION, locate_file=lambda path: Path(name) / path)
            spec = SimpleNamespace(origin=str(expected) + ".other")
            ort = Mock(__version__=silero.VERSION)
            ort.get_available_providers.return_value = [silero.PROVIDER]
            session = ort.InferenceSession.return_value
            with patch.object(silero.metadata, "distribution", return_value=dist), \
                    patch.object(silero.util, "find_spec", return_value=spec), \
                    patch.dict(sys.modules, onnxruntime=ort):
                with self.assertRaisesRegex(RuntimeError, "isolated"):
                    silero._session(b"test")
                spec.origin = str(expected)
                dist.version = "0.0.0"
                with self.assertRaisesRegex(RuntimeError, "isolated"):
                    silero._session(b"test")
                dist.version = silero.VERSION
                ort.get_available_providers.return_value = ["OtherProvider"]
                with self.assertRaisesRegex(RuntimeError, silero.PROVIDER):
                    silero._session(b"test")
                ort.InferenceSession.assert_not_called()
                ort.get_available_providers.return_value = [silero.PROVIDER]
                session.get_providers.return_value = [silero.PROVIDER]
                session.get_inputs.return_value = []
                with self.assertRaisesRegex(RuntimeError, "graph"):
                    silero._session(b"test")
                session.disable_fallback.assert_called_once()

    def test_last_context_extra_frame_and_block_carry(self):
        samples = np.linspace(.1, .9, 4 * 512 + 504, dtype=np.float32)
        before = samples.copy()
        with patch.object(silero, "load_model", return_value=self.session), patch.object(silero, "BLOCK", 2):
            get_speech_timestamps(samples, **self.params)
            first, second, last = self.session.seen
            self.assertEqual([a.shape for a, _, _ in self.session.seen], [(2,576),(2,576),(1,576)])
            self.assertEqual([p[1:] for p in self.session.seen], [(0.,0.), (2.,4.), (4.,8.)])
            np.testing.assert_array_equal(first[0][0, :64], 0)
            np.testing.assert_array_equal(second[0][0, :64], samples[960:1024])
            np.testing.assert_array_equal(last[0][0, :64], samples[1984:2048])
            np.testing.assert_array_equal(last[0][0, -64:], 0)
            np.testing.assert_array_equal(samples, before)
            self.session.seen.clear()
            get_speech_timestamps(samples[:1024], **self.params)
            self.assertEqual([len(item[0]) for item in self.session.seen], [2,1])
            np.testing.assert_array_equal(self.session.seen[-1][0][0, 64:], 0)

    def test_rejects_malformed_graph_outputs(self):
        with patch.object(silero, "load_model", return_value=Mock()) as loaded:
            good = np.zeros((1, 1, 128), dtype=np.float32)
            score = np.zeros(1, dtype=np.float32)
            for row in ((score + np.nan, good, good), (score - .01, good, good),
                        (score.astype(np.float64), good, good), (np.repeat(score, 2), good, good),
                        (score, good[:, :, 1:], good), (score, good, good + np.inf)):
                loaded.return_value.run.return_value = row
                with self.assertRaisesRegex(RuntimeError, "invalid Silero"):
                    segments(bytes(16), True, self.params)

    def test_padding_gate_minimum_and_release(self):
        with patch.object(silero, "load_model", return_value=self.session):
            # Ignore the short first turn at equality, then divide a 3-frame
            # gap between two 2-frame margins without double-counting samples.
            x = np.repeat(np.array([1,0,0,0,1,1,0,0,0,1,1,0,0,0], dtype="<i2") * 20000, 512)
            params = dict(self.params, min_speech_duration_ms=32, speech_pad_ms=64)
            expected = [(1024, 3840), (3840, 6656)]
            self.assertEqual(segments(x.tobytes(), True, params), expected)
            spans = get_speech_timestamps(x, vad_options=SileroVadOptions(**params))
            self.assertEqual(spans, [dict(start=a,end=b) for a,b in expected])

    def test_maximum_speech_prefers_last_pause(self):
        with patch.object(silero, "load_model", return_value=self.session):
            x = np.repeat(np.array([1]*6 + [0]*5 + [1]*10, dtype="<i2") * 20000, 512)
            params = dict(self.params, min_silence_duration_ms=2000, speech_pad_ms=0)
            expected = [(0, 3072), (5632, 10752)]
            self.assertEqual(segments(x.tobytes(), True, params, .544), expected)
            live = StreamSegmenter(.544, True, params)
            rows = list(live.push(x.tobytes(), final=True))
            self.assertEqual([(i, i+len(p)//2) for i, p in rows], expected)

    def test_stream_previews_reset_independent_state_and_original_pcm(self):
        rng = np.random.default_rng(4250)
        x = np.repeat(rng.integers(0, 2, 600, dtype="<i2") * 24576, 1024)
        x = x[:-87]
        with patch.object(silero, "load_model", return_value=self.session):
            for cap, pad, minimum in ((.48, 0, 0), (1.0, 180, 64), (1.2, 320, 240)):
                opts = dict(self.params, speech_pad_ms=pad, min_speech_duration_ms=minimum)
                expected = segments(x.tobytes(), True, opts, cap)
                self.assertGreater(len(expected), 1)
                a, b = [StreamSegmenter(cap, True, opts) for _ in range(2)]
                whole = list(a.push(memoryview(x), final=True))
                self.assertEqual([(i,i+len(p)//2) for i,p in whole], expected)
                self.assertEqual((a.samples, a.pending), (len(x), 0))
                actual = []
                for i in range(0, len(x), 5811):
                    actual.extend(b.push(memoryview(x[i:i+5811])))
                    self.assertEqual(b.preview(), b.preview())
                    self.assertEqual(b.samples, min(len(x), i+5811))
                    self.assertLessEqual(b.pending, b.buffer_limit)
                actual.extend(b.push(b"", final=True))
                self.assertEqual(actual, whole)
                for offset, raw in actual:
                    self.assertEqual(raw, x[offset:offset+len(raw)//2].tobytes())
                b.reset()
                self.assertEqual((b.samples, b.pending), (0, 0))
                self.assertEqual(list(b.push(bytes(16000), final=True)), [])
                self.assertEqual(b._silero.h.item(0), 0)
                self.assertEqual(b._silero.c.item(0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
