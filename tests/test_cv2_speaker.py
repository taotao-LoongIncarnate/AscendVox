"""Speaker similarity contract tests and optional real CPU checks on synthetic noise."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_speaker_check as check

MODEL = None
if "--model" in sys.argv:
    index = sys.argv.index("--model")
    MODEL = Path(sys.argv[index+1])
    del sys.argv[index:index+2]


def write_wave(path, seconds=1, rate=24000, seed=7, silent=False):
    samples = rate * seconds
    data = bytes(2*samples) if silent else random.Random(seed).randbytes(2*samples)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(data)
    return data


class EncoderDouble:
    versions = {"provider": "fake"}

    def __init__(self):
        self.signals = {name: bytes([i])*check.RATE for i, name in enumerate(
            ["quiet.wav", "ref.wav", "negative.wav", "left.wav", "right.wav", "opposite.wav"])}
        self.reads = []

    def read(self, path, generated):
        self.reads.append((path.name, generated))
        if path.name == "private_path.wav":
            raise RuntimeError("sensitive name must stay out of errors")
        data = self.signals[path.name]
        return data, data

    def __call__(self, samples):
        return [[0., 0.], [1., 0.], [0., 1.], [.8, .6], [.6, .8], [-1., 0.]][samples[0]]

    def quiet(self, samples):
        return not any(samples)


class SpeakerCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.input = self.d / "inputs"
        self.model = EncoderDouble()
        self.row = dict(id="private-clip", language="zh", prompt_wav="ref.wav",
                        candidate={"wav": "left.wav", "hypothesis": "unused transcript", "seams": []},
                        reference="private text", unit="char", control_prompt_wav="negative.wav",
                        baseline={"wav": "right.wav"})

    def write(self, *rows):
        self.input.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return self.input

    def run_rows(self, *rows, **kwargs):
        return check.evaluate(self.write(*rows), self.model, **kwargs)

    def test_pairing_uses_worst_clip_not_only_mean(self):
        row2 = dict(self.row, id="two", candidate={"wav": "right.wav"}, baseline={"wav": "left.wav"})
        result = self.run_rows(self.row, row2, min_cosine=.61, min_margin=0., max_regression=.1)
        self.assertEqual((result["clips"], result["distinct_prompt_audio"]), (2, 1))
        self.assertFalse(result["quality_approved"])
        group = result["groups"]["zh"]
        self.assertAlmostEqual(group["mean_paired_delta"], 0.)
        self.assertAlmostEqual(group["worst_regression"], .2)
        self.assertCountEqual(group["failed_checks"], ["min_cosine", "min_margin", "max_regression"])
        cand = group["candidate"]
        self.assertEqual((cand["unique_audio"], cand["short_clips"], cand["audio_s"]), (2, 2, 2.))
        self.assertEqual(cand["control_at_least_as_close"], 1)
        self.assertAlmostEqual(cand["mean_cosine"], .7)
        self.assertAlmostEqual(cand["mean_control_cosine"], .7)
        self.assertAlmostEqual(cand["min_margin"], -.2)
        self.assertEqual(self.model.reads.count(("ref.wav", False)), 1)
        self.assertEqual(self.model.reads.count(("negative.wav", False)), 1)

    def test_per_language_and_negative_cosine(self):
        row = dict(self.row, id="other", language="en", candidate={"wav": "opposite.wav"})
        result = self.run_rows(self.row, row, min_cosine=0., max_regression=1.)
        self.assertEqual(result["groups"]["zh"]["failed_checks"], [])
        en = result["groups"]["en"]
        self.assertEqual(en["candidate"]["min_cosine"], -1.)
        self.assertAlmostEqual(en["worst_regression"], 1.6)
        self.assertEqual(en["failed_checks"], ["min_cosine", "max_regression"])

    def test_controls_and_baselines_are_optional(self):
        for key in ("control_prompt_wav", "baseline"):
            del self.row[key]
        report = self.run_rows(self.row, dict(self.row, id="two"))
        group = report["groups"]["zh"]
        self.assertNotIn("min_margin", group["candidate"])
        self.assertNotIn("baseline", group)
        self.assertEqual((group["candidate"]["clips"], group["candidate"]["unique_audio"]), (2, 1))
        self.assertRaises(ValueError, self.run_rows, self.row, min_margin=.1)
        self.assertRaises(ValueError, self.run_rows, self.row, max_regression=0.)

    def test_uneven_windows_cover_tail_without_quiet_scores(self):
        # 7 seconds -> 3 near-equal windows with the final sample retained.
        size = check.RATE * 7
        x = bytes([3])*(size//3) + bytes(2*size//3-size//3) + bytes([4])*(size-2*size//3)
        self.model.signals["long.wav"] = x
        row = dict(self.row, candidate={"wav": "long.wav"})
        scored = self.run_rows(row, window_s=2)["groups"]["zh"]["candidate"]
        self.assertEqual((scored["windowed_clips"], scored["scored_windows"], scored["quiet_windows"]),
                         (1, 2, 1))
        self.assertAlmostEqual(scored["min_window_cosine"], .6)
        self.assertAlmostEqual(scored["max_within_clip_range"], .2)
        self.assertAlmostEqual(scored["min_window_margin"], -.2)
        self.assertEqual(scored["windows_control_at_least_as_close"], 1)
        self.assertEqual(scored["audio_s"], 7)
        gated = self.run_rows(row, window_s=2, min_margin=0., min_window_cosine=.7, min_window_margin=0.)
        self.assertCountEqual(gated["groups"]["zh"]["failed_checks"],
                              ["quiet_windows", "min_window_cosine", "min_window_margin"])
        disabled = self.run_rows(row, window_s=0)["groups"]["zh"]["candidate"]
        self.assertEqual(disabled["windowed_clips"], 0)
        self.assertIsNone(disabled["min_window_cosine"])

    def test_require_evidence_on_every_windowed_clip(self):
        for opts in (dict(window_s=0, min_window_margin=.1), dict(min_window_cosine=.5),
                     dict(min_window_margin=.5), dict(min_window_cosine=-1.5)):
            self.assertRaises(ValueError, self.run_rows, self.row, **opts)
        self.model.signals["long.wav"] = bytes([3])*check.RATE*7
        row = dict(self.row, candidate={"wav": "long.wav"})
        self.assertFalse(self.run_rows(row, min_window_margin=0.)["groups"]["zh"]["failed_checks"])
        self.assertRaises(ValueError, self.run_rows, row, dict(self.row, id="two"), min_window_cosine=.5)
        del row["control_prompt_wav"]
        self.assertRaises(ValueError, self.run_rows, row, min_window_margin=0.)
        res = self.run_rows(row, min_window_cosine=.8)
        self.assertNotIn("min_window_margin", res["groups"]["zh"]["candidate"])

    def test_window_gate_finds_one_switched_segment(self):
        unit = check.RATE * 3
        self.model.signals["switched.wav"] = bytes([3])*(7*unit) + bytes([4])*unit
        self.model.signals["original.wav"] = bytes([3])*(8*unit)
        row = dict(self.row, candidate={"wav": "switched.wav"}, baseline={"wav": "original.wav"})
        report = self.run_rows(row, min_margin=0., min_window_margin=0.)
        group = report["groups"]["zh"]
        self.assertEqual(group["failed_checks"], ["min_window_margin"])
        self.assertEqual(group["candidate"]["scored_windows"], 8)
        self.assertEqual(group["candidate"]["windows_control_at_least_as_close"], 1)
        self.assertEqual(group["baseline"]["windows_control_at_least_as_close"], 0)
        self.assertAlmostEqual(group["worst_regression"], 0.)

    def test_bad_thresholds(self):
        for opts in (dict(window_s=True), dict(window_s=1), dict(window_s=31), dict(window_s=-1),
                     dict(min_margin=2.1), dict(min_cosine=math.nan), dict(min_margin=math.inf),
                     dict(min_cosine=-2.), dict(max_regression=-.01), dict(max_regression=3.)):
            self.assertRaises(ValueError, self.run_rows, self.row, **opts)

    def test_reject_mixed_or_incomplete_manifest(self):
        for key in ("control_prompt_wav", "baseline"):
            partial = dict(self.row, id="two")
            del partial[key]
            self.assertRaises(ValueError, self.run_rows, self.row, partial)
        self.assertRaises(ValueError, self.run_rows)
        self.assertRaises(ValueError, self.run_rows, self.row, self.row)
        for change in (dict(id=" "), dict(language="private/speaker"), dict(candidate={}),
                       dict(candidate={"wav": "left.wav", "embedding": [1., 0.]}),
                       dict(prompt_embedding=[1., 0.]), dict(baseline=None), dict(prompt_wav=1)):
            self.assertRaises(ValueError, self.run_rows, dict(self.row, **change))
        self.input.write_text('{"id":"one","id":"two","language":"zh","prompt_wav":"ref.wav",'
                              '"candidate":{"wav":"left.wav"}}')
        self.assertRaises(ValueError, check.evaluate, self.input, self.model)

    def test_reject_accidental_scoring_of_reused_prompt(self):
        self.model.signals["copy.wav"] = self.model.signals["ref.wav"]
        for change in (dict(control_prompt_wav="copy.wav"), dict(candidate={"wav": "copy.wav"}),
                       dict(baseline={"wav": "negative.wav"})):
            self.assertRaises(ValueError, self.run_rows, dict(self.row, **change))

    def test_reports_are_aggregate_only_and_errors_redacted(self):
        self.write(self.row)
        with patch.object(check, "WeSpeaker", return_value=self.model):
            out = io.StringIO()
            with redirect_stdout(out):
                code = check.main([str(self.input), "--model", "unused", "--min-margin", ".25"])
            self.assertEqual(code, 1)
            report = json.loads(out.getvalue())
            self.assertEqual(report["metric_scope"], "speaker_similarity_only")
            for secret in ("private", "left.wav", "ref.wav", "negative.wav", "unused", str(self.d)):
                self.assertNotIn(secret, out.getvalue())
            self.write(dict(self.row, candidate={"wav": "private_path.wav"}))
            errors = io.StringIO()
            with self.assertRaises(SystemExit) as e, redirect_stderr(errors):
                check.main([str(self.input), "--model", "unused"])
            self.assertEqual(e.exception.code, 2)
            self.assertIn("row 1", errors.getvalue())
            self.assertNotIn("private_path", errors.getvalue())
            self.assertNotIn("sensitive name", errors.getvalue())

    def test_wave_corruption_and_limits(self):
        path = self.d / "test.wav"
        pcm = write_wave(path)
        raw, n = check._wav_bytes(path)
        self.assertEqual(n, len(pcm))
        for invalid in (raw[:-2], b"text" + raw[4:], raw + b"junk",
                        raw[:4] + struct.pack("<I", len(raw)-10) + raw[8:-2]):
            path.write_bytes(invalid)
            self.assertRaises(ValueError, check._wav_bytes, path)
        self.assertRaises(ValueError, check._read, path, 10)

    def test_model_pin_before_import_and_file_type(self):
        path = self.d / "model.onnx"
        path.write_bytes(b"fixture")
        with patch.object(check, "ONNX_BYTES", 7):
            self.assertRaisesRegex(ValueError, "digest", check.WeSpeaker, path)
        link = self.d / "link"
        link.symlink_to(path)
        self.assertRaises(ValueError, check._read, link, 10)
        pipe = self.d / "pipe"
        os.mkfifo(pipe)
        self.assertRaises(ValueError, check._read, pipe, 10)

    @unittest.skipUnless(MODEL, "pass --model to check the pinned ONNX encoder")
    def test_real_model_matches_independent_input(self):
        import numpy as np
        import torch
        import torchaudio

        engine = check.WeSpeaker(MODEL)
        path = self.d / "left.wav"
        pcm = write_wave(path, seconds=2)
        x, _ = engine.read(path, True)
        # Construct the input directly from PCM16 without going through libsndfile.
        raw = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32))
        expected = torchaudio.transforms.Resample(24000, 16000)(raw)
        self.assertTrue(torch.equal(expected, x))
        feat = torchaudio.compliance.kaldi.fbank(expected[None], num_mel_bins=80, frame_length=25,
                                                frame_shift=10, sample_frequency=16000, window_type="hamming")
        wanted = engine.session.run(None, {"feats": (feat - feat.mean(0))[None].numpy()})[0][0]
        self.assertEqual(engine(x), wanted.tolist())
        self.assertTrue(np.isfinite(wanted).all())
        self.assertEqual(wanted.shape, (256,))
        for i, name in enumerate(["ref.wav", "negative.wav", "right.wav"]):
            write_wave(self.d / name, seed=10+i, rate=22050 if i == 0 else 24000)
        a = check.evaluate(self.write(self.row), engine)
        self.assertEqual(a, check.evaluate(self.input, engine))
        self.assertEqual(a["groups"]["zh"]["candidate"]["audio_s"], 2.)

    @unittest.skipUnless(MODEL, "pass --model to check the pinned ONNX encoder")
    def test_real_audio_rejections(self):
        import numpy as np
        import soundfile

        engine = check.WeSpeaker(MODEL)
        path = self.d / "test.wav"
        write_wave(path, rate=16000)
        self.assertRaises(ValueError, engine.read, path, True)
        write_wave(path, silent=True)
        self.assertRaises(ValueError, engine.read, path, True)
        soundfile.write(path, np.full(24000, .75), 24000, subtype="PCM_16")
        self.assertRaises(ValueError, engine.read, path, True)
        soundfile.write(path, np.column_stack((np.full(22050, -.3), np.full(22050, .3))),
                        22050, subtype="PCM_24")
        self.assertRaises(ValueError, engine.read, path, False)
        for data in (np.full(16000, np.nan), np.ones(16000), np.arange(16000), np.zeros(100)):
            soundfile.write(path, data.astype("float32"), 16000, subtype="FLOAT")
            self.assertRaises(ValueError, engine.read, path, False)
        soundfile.write(path, np.linspace(-.3, .3, 16000, dtype="float32"), 16000, subtype="FLOAT")
        self.assertEqual(len(engine.read(path, False)[0]), 16000)
        self.assertRaises(ValueError, engine.read, path, True)


if __name__ == "__main__":
    unittest.main()
