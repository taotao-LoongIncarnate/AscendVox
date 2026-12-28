"""Compare registered Whisper CPU extraction against the complete local HF reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--manifest", type=Path, action="append", default=[])
options, rest = parser.parse_known_args()
ROOT = options.stage.resolve(strict=True)
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app/fullserve157")]
from _full157.whisper_backend import Backend, CompactWhisper
from offline752 import ingest, read_request


KWARGS = dict(sampling_rate=16000, return_tensors="pt", padding="max_length", truncation=False)


def speech(manifests):
    result = []
    for manifest in manifests:
        languages = sorted({json.loads(row)["language"] for row in manifest.read_text().splitlines()})
        rows, jobs = ingest(manifest.resolve(strict=True), languages)
        if not jobs or len(rows) != len(jobs):
            raise ValueError("use complete orders of single-window recordings")
        for row, path in jobs[:4]:
            result.append(np.frombuffer(read_request(row, path), dtype="<i2").astype(np.float32)/32768)
    return result


class Features(unittest.TestCase):
    @torch.inference_mode()
    def test_full_window_equivalence(self):
        samples = speech(options.manifest)
        rng = np.random.default_rng(24)
        for bins in (80, 128):
            with self.subTest(bins=bins):
                full = WhisperFeatureExtractor(feature_size=bins)
                compact = CompactWhisper(full, torch)
                batches = [[s] for s in samples]
                if samples:
                    batches.extend([samples[:4], samples[:8]])
                batches.extend([[np.zeros(1, np.float32)], [np.zeros(20001, np.float32), np.ones(12000, np.float32)]])
                for width in (1, 2, 4):
                    for n in (1, 159, 280, 281, 639, 9880, 9881, 16000, 20120, 20121,
                              64001, 144087, 470681, 479640, 480000):
                        batches.append([rng.integers(-32768, 32768, max(1, n//(i+1)),
                                                   dtype=np.int16).astype(np.float32)/32768 for i in range(width)])
                frames = 0
                for pcm in batches:
                    expected = full(pcm, **KWARGS).input_features
                    result = compact(pcm, **KWARGS)
                    actual, k = result.input_features, result.computed_frames
                    frames += k*len(pcm)
                    self.assertTrue(torch.equal(expected, actual),
                                    (bins, k, list(map(len, pcm)), (actual-expected).abs().max().item()))
                    self.assertEqual(tuple(actual.shape), (len(pcm), bins, 3000))
                    self.assertTrue(actual.is_contiguous())
                    if k < 3000:
                        self.assertGreaterEqual((k-1)*160-200, max(map(len, pcm)))
                        self.assertTrue(torch.equal(actual[..., k:], actual[..., -1:].expand(-1, -1, 3000-k)))
                print(json.dumps(dict(mel_bins=bins, batches=len(batches), rows=sum(map(len, batches)),
                                      compact_frames=frames, full_frames=sum(map(len, batches))*3000,
                                      equal=True, hf=transformers.__version__, torch=torch.__version__)), flush=True)

    def test_unsupported_extractors_and_requests_fail_closed(self):
        reference = WhisperFeatureExtractor()
        for name, value in dict(dither=.1, padding_value=1, padding_side="left", return_attention_mask=True,
                                feature_size=100, n_fft=256, sampling_rate=8000, hop_length=80, n_samples=240000).items():
            old = getattr(reference, name)
            setattr(reference, name, value)
            with self.subTest(field=name), self.assertRaises(ValueError):
                CompactWhisper(reference, torch)
            setattr(reference, name, old)
        compact = CompactWhisper(reference, torch)
        for values in ([], [np.zeros(0)], [np.zeros(480001)]):
            with self.assertRaises(ValueError):
                compact(values, **KWARGS)
        with self.assertRaises(ValueError):
            compact([np.zeros(16000)], **dict(KWARGS, truncation=True))

    @torch.inference_mode()
    def test_cpu_worker_uses_a_separate_extractor_and_same_owner_and_pcm_only(self):
        rng = np.random.default_rng(61)
        pcm = tuple(rng.integers(-32768, 32768, n, dtype="<i2").tobytes() for n in (16000, 37123))
        requests = [SimpleNamespace(pcm=row) for row in pcm]
        waveforms = [np.frombuffer(row, dtype="<i2").astype("float32")/32768 for row in pcm]
        for bins in (80, 128):
            for mode in ("prefetch", "compact-prefetch"):
                with self.subTest(bins=bins, mode=mode):
                    engine = Backend.__new__(Backend)
                    engine.torch, engine.np = torch, np
                    engine.args = SimpleNamespace(short=False)
                    engine.eager_frontend = mode
                    reference = WhisperFeatureExtractor(feature_size=bins)
                    engine.fe = reference if mode == "prefetch" else CompactWhisper(reference, torch)
                    engine.model = SimpleNamespace(config=SimpleNamespace(num_mel_bins=bins))
                    engine._infer = lambda batch, *, prepared: prepared.input_features
                    processor = engine.make_cpu_preparer()
                    self.assertIsNot(processor.extractor, engine.fe)
                    self.assertFalse(hasattr(processor, "model"))
                    with self.assertRaises(ValueError):
                        engine.make_cpu_preparer()
                    with ThreadPoolExecutor(1) as pool:
                        prepared = pool.submit(processor, pcm).result(60)
                    expected = reference(waveforms, **KWARGS).input_features
                    self.assertTrue(torch.equal(engine.infer_prepared(requests, prepared), expected))
                    replaced = SimpleNamespace(pcm=bytes(bytearray(pcm[0])))
                    self.assertEqual(replaced.pcm, pcm[0])
                    self.assertIsNot(replaced.pcm, pcm[0])
                    for wrong in (requests[::-1], [requests[0]], [replaced, requests[1]]):
                        with self.assertRaises(ValueError):
                            engine.infer_prepared(wrong, prepared)
                    for replaced in ((object(), pcm, prepared[-1]),
                                     (processor, pcm, SimpleNamespace(input_features=expected.half())),
                                     (processor, pcm, SimpleNamespace(input_features=expected[..., :-1]))):
                        with self.assertRaises(ValueError):
                            engine.infer_prepared(requests, replaced)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *rest])
