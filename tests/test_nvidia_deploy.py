"""Offline staging and integrity checks, with no model or CANN installation."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment.nvidia_speech import package
from deployment.profiles import read_pins
from kernels import temporal


class KitTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_each_native_subset_matches_only_its_sdk_selection(self):
        all_pins = package.manifest()
        observed = {}
        for selection in ("parakeet", "nemotron", "canary", "parakeet,canary", "nemotron,parakeet"):
            with self.subTest(selection=selection):
                models = set(selection.split(","))
                out = self.root / selection
                pins = package.selected_manifest(ROOT, selection)
                observed.update(pins)
                self.assertEqual(pins, {k: all_pins[k] for k in pins})
                self.assertEqual("models/transducer/decoding.py" in pins, models != {"canary"})
                self.assertEqual("models/nemotron/streaming.py" in pins, "nemotron" in models)
                self.assertEqual(package.stage(out, models=selection), len(pins) + 1)
                self.assertEqual(read_pins(out / "SHA256SUMS"), pins)
                rows = subprocess.check_output([sys.executable, "-B", "-S", "-m", "ascendvox", "models"],
                                               cwd=out, timeout=30)
                self.assertEqual({row["family"] for row in json.loads(rows)}, models)
                with self.assertRaises(ValueError):
                    package.sources(ROOT, all_pins, models=selection)
        self.assertEqual(observed, all_pins)
        with self.assertRaisesRegex(ValueError, "NVIDIA speech"):
            package.selected_manifest(ROOT, "whisper")
        with self.assertRaises(ValueError):
            package.selected_manifest(ROOT, "fastconformer")

    def test_inventory_and_standalone_discovery(self):
        out = self.root / "runtime"
        pins = package.manifest()
        self.assertEqual(package.stage(out), len(pins)+1)
        self.assertEqual(read_pins(out / "SHA256SUMS"), pins)
        self.assertTrue({"serving/speech_http.py", "sdk/nvidia_speech.py", "models/fastconformer/network.py",
                         "kernels/temporal.py", "kernels/fusion/decision.asc"} <= pins.keys())
        self.assertFalse(any("whisper" in f or "cosyvoice2" in f for f in pins))
        for name, pin in pins.items():
            self.assertEqual(sha256((out/name).read_bytes()).hexdigest(), pin)
        with self.assertRaises(ValueError):
            package.stage(out)
        with self.assertRaises(ValueError):
            package.stage(ROOT / "never-stage-in-checkout")
        for family in ("parakeet", "nemotron", "canary"):
            cmd = [sys.executable, "-BS", "-m", "ascendvox", "transcribe", "--family", family, "--help"]
            single = subprocess.run(cmd, cwd=out, capture_output=True, check=True, timeout=30)
            self.assertIn(b"--expected-id", single.stdout)
            result = subprocess.run([sys.executable, "-BS", "-m", "ascendvox", family, "serve", "--help"],
                                    cwd=out, capture_output=True, check=True, timeout=30)
            self.assertIn(b"--queue-size", result.stdout)
            self.assertEqual(b"--stream-seconds" in result.stdout, family == "nemotron")

    def test_wrong_sources_and_manifest(self):
        current = package.manifest()
        with self.assertRaisesRegex(ValueError, "layout"):
            package.sources(ROOT, {**current, "malicious.py": "a" * 64})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            package.sources(ROOT, {**current, "kernels/temporal.py": "b" * 64})
        with patch.object(package, "SOURCES_SHA256", "a"*64), self.assertRaises(ValueError):
            package.stage(self.root / "wrong")
        self.assertFalse((self.root / "wrong").exists())

    def test_reviewed_ascendc_files_and_binary_identity(self):
        for src, pin in temporal.HEADERS.items():
            self.assertEqual(sha256((ROOT / "kernels/fusion" / src).read_bytes()).hexdigest(), pin)
        for lib, (src, pin, entry) in temporal.REVIEWED.items():
            source = (ROOT / "kernels/fusion" / src).read_bytes()
            self.assertEqual(sha256(source).hexdigest(), pin)
            self.assertIn(entry.encode(), source)
            (self.root / lib).write_bytes(b"fixture-" + src.encode())
        manifest = temporal._manifest(self.root, "fixture")
        raw = (json.dumps(manifest, sort_keys=True) + "\n").encode()
        (self.root / "kernels.json").write_bytes(raw)
        expected = sha256(raw).hexdigest()
        self.assertEqual(temporal.verify(self.root, expected), expected)
        with patch.dict(temporal.HEADERS, {"decision_core.h": "a" * 64}):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                temporal.verify(self.root, expected)
            with self.assertRaisesRegex(ValueError, "review source"):
                temporal.build(self.root / "unreviewed")
        with self.assertRaisesRegex(ValueError, "identity"):
            temporal.verify(self.root, "f" * 64)
        with patch("ctypes.CDLL") as loader:
            with self.assertRaisesRegex(ValueError, "910B3"):
                temporal.Temporal(None, self.root, SimpleNamespace(type="cpu"), expected)
            loader.assert_not_called()
        (self.root / temporal.LIB).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            temporal.verify(self.root, expected)
        linked = self.root / "alternative"
        (self.root / temporal.CHOICE).rename(linked)
        (self.root / temporal.CHOICE).symlink_to(linked)
        with self.assertRaisesRegex(ValueError, "invalid kernel file"):
            temporal.verify(self.root, expected)


if __name__ == "__main__":
    unittest.main()
