"""FP32 numerical checks for the fast Whisper frontend. NPU use requires --npu."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
NPU = "--npu" in sys.argv
if NPU:
    sys.argv.remove("--npu")
APP = ROOT / "app"
sys.path[:0] = [str(APP), str(APP / "kit/app/fullserve157")]
import av_paths
from _full157.whisper_backend import CompactWhisper
from models.whisper import spectral
from model_runtime import bind_eager_options

KW = dict(sampling_rate=16000, return_tensors="pt", padding="max_length", truncation=False)


class Placement(unittest.TestCase):
    def test_plan_rejects_cpu_staging_for_npu_request(self):
        with patch.dict(os.environ, ASCENDVOX_EAGER_FRONTEND="npu-dft"):
            plan = dict(engine="eager", device="cpu", dtype="float16")
            with self.assertRaisesRegex(ValueError, "npu-dft"):
                bind_eager_options(plan, threads=1)
            self.assertEqual(bind_eager_options(dict(plan), threads=1, sdk=True)["eager_frontend"], "sdk_windows")
            ok = bind_eager_options(dict(plan, device="910B3"), threads=1)
            self.assertEqual(ok["eager_frontend"], "npu-dft")
            with self.assertRaises(ValueError):
                bind_eager_options(dict(plan, device="910B3", dtype="float32"), threads=1)


class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
            import torch
            from transformers import WhisperFeatureExtractor
        except ImportError:
            if NPU:
                raise
            raise unittest.SkipTest("optional torch and transformers")
        torch.set_num_threads(1)
        cls.t, cls.np, cls.extractor = torch, np, WhisperFeatureExtractor
        cls.owner = NS(torch=torch, np=np, device="cpu")
        if NPU:
            import torch_npu
            if torch.npu.device_count() != 1 or "910B3" not in torch.npu.get_device_name(0):
                raise RuntimeError("expected exactly one visible 910B3")
            torch.npu.set_device(0)
            cls.npu = NS(torch=torch, np=np, device="npu", acc=torch.npu)

    def groups(self):
        np = self.np
        rng = np.random.default_rng(125)
        def wave(length):
            return rng.integers(-32768, 32768, length, dtype=np.int16).astype(np.float32) / 32768
        impulse = np.zeros(480000, np.float32)
        impulse[0], impulse[-1] = -1., .5
        return [[np.zeros(1, np.float32), wave(159), wave(160), wave(161)],
                [wave(9880), wave(9881), wave(19436)],
                [wave(479999), wave(480000), wave(7), impulse],
                [np.ones(480000, np.float32)*.98, np.sin(np.arange(160000)*.025).astype(np.float32)]]

    def test_direct_compact_matches_hf_before_encoder(self):
        t = self.t
        for bins in (80, 128):
            fe = self.extractor(feature_size=bins)
            self.owner.fe = fe
            spectral.install(self.owner, "compact-stft")
            with t.inference_mode():
                for index, waves in enumerate(self.groups(), 1):
                    expected = fe(waves, **KW).input_features
                    actual = self.owner.fe(waves, **KW)
                    self.assertTrue(t.equal(expected, actual.input_features))
                    self.assertEqual(actual.computed_frames, CompactWhisper.frames(max(map(len, waves))))
                    self.assertEqual(self.owner.fe.completed, index)

    def test_dft_including_padded_bins_and_boundary_reflection(self):
        t = self.t
        for bins in (80, 128):
            fe = self.extractor(feature_size=bins)
            with t.inference_mode():
                matrix, filters = spectral.fourier_tables(t, self.np, t.from_numpy(fe.mel_filters).float(), "cpu")
                if NPU:
                    self.npu.fe = fe
                    spectral.install(self.npu, "npu-dft")
                for index, waves in enumerate(self.groups(), 1):
                    want = fe(waves, **KW).input_features
                    padded = t.zeros(len(waves), 480000)
                    for dst, wave in zip(padded, waves):
                        dst[:len(wave)].copy_(t.from_numpy(wave))
                    ref = spectral.normalize(spectral.project(padded, matrix, filters), t)
                    self.assertLess((ref-want).abs().max().item(), 0.0005)
                    if NPU:
                        actual = self.npu.fe(waves, **KW)
                        self.assertEqual(actual.input_features.device.type, "npu")
                        self.assertEqual(actual.computed_frames, 3000)
                        diff = (actual.input_features.cpu()-want).abs()
                        print("DFT", bins, index, "peak", diff.max().item(), "mean", diff.mean().item(), flush=True)
                        self.assertLess(diff.max().item(), .001)
                        self.assertLess(diff.mean().item(), .00001)

    def test_no_changed_owner_or_precision_and_no_silent_fallback(self):
        t = self.t
        fe = self.extractor(feature_size=80)
        self.owner.fe = fe
        with self.assertRaises(ValueError):
            spectral.install(self.owner, "npu-dft")
        spectral.install(self.owner, "compact-stft")
        def infer():
            with t.inference_mode():
                return self.owner.fe(self.groups()[0], **KW)
        with ThreadPoolExecutor(1) as pool, self.assertRaises(ValueError):
            pool.submit(infer).result()
        with t.inference_mode():
            for invalid in ([], [self.np.zeros(6)], [self.np.zeros(0, self.np.float32)],
                            [self.np.zeros(480001, self.np.float32)]):
                with self.assertRaises(ValueError):
                    self.owner.fe(invalid, **KW)
            with self.assertRaises(ValueError):
                self.owner.fe(self.groups()[0], **dict(KW, truncation=True))
            with t.autocast("cpu"), self.assertRaises(ValueError):
                infer()
        self.assertEqual(self.owner.fe.completed, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
