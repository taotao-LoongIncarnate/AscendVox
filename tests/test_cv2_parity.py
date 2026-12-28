"""Gate and privacy checks. Full paired inference uses tools/cv2_parity.py separately."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_parity as parity


class Gates(unittest.TestCase):
    def call(self, run, *options):
        stream = io.StringIO()
        previous = logging.root.manager.disable
        self.addCleanup(logging.disable, previous)
        with patch.dict(os.environ), patch.object(parity, "run", run), redirect_stdout(stream):
            code = parity.main(["--upstream", "external", "--model-dir", "model", *options])
        self.assertNotIn("private_fixture", stream.getvalue())
        return code, json.loads(stream.getvalue()) if stream.getvalue() else None

    def test_reject_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "cosyvoice").mkdir()
            (base / "cosyvoice/__init__.py").write_text("raise AssertionError()")
            with self.assertRaises(ValueError):
                parity._upstream(base)

    def test_reject_unverified_default_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "example.wav"
            audio.write_bytes(b"fixture")
            args = type("Inputs", (), dict(prompt_wav=audio, prompt_text_file=None, upstream=Path(tmp)))
            with self.assertRaises(ValueError):
                parity._inputs(args)

    def test_error_is_redacted(self):
        def fail(args, report):
            print("private_fixture")
            raise ValueError("private_fixture")

        code, data = self.call(fail)
        self.assertEqual((code, data["passed"], data["error"]), (2, False, "ValueError"))

    def test_numeric_mismatch_nonzero(self):
        def fail(args, report):
            parity._require(False)

        code, data = self.call(fail)
        self.assertEqual((code, data["passed"]), (1, False))

    def test_bistream_requires_explicit_target(self):
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            self.call(lambda *_: self.fail("unexpected comparison"), "--bistream")

    def test_bistream_mismatch_keeps_index_and_excludes_inputs(self):
        def fail(args, report):
            self.assertTrue(args.bistream)
            self.assertEqual(args.forced_steps, 256)
            report["decoder"] = dict(bistream=True, first_input_difference=84)
            raise parity.Mismatch("private_fixture")

        code, data = self.call(fail, "--bistream", "--text-file", "private_fixture",
                               "--forced-steps", "256")
        self.assertEqual((code, data["passed"], data["decoder"]["first_input_difference"]), (1, False, 84))

    def test_results_are_exclusive_and_local(self):
        def success(args, report):
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            print("private_fixture")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            code, data = self.call(success, "--output", str(out), "--seed", "7", "--forced-steps", "9")
            self.assertEqual((code, data), (0, None))
            payload = out.read_text()
            self.assertNotIn("private_fixture", payload)
            report = json.loads(payload)
            self.assertEqual((report["seed"], report["forced_steps"], report["passed"]), (7, 9, True))
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.call(success, "--output", str(out))
            self.assertEqual(out.read_text(), payload)

    @unittest.skipUnless(find_spec("torch"), "requires CPU torch")
    def test_peak_rms_nonempty_and_finite(self):
        import torch

        def compare(x, y):
            parity._compare({"checks": {}}, "case", x, y, "features")

        x = torch.zeros(1024)
        compare(x, x.clone())
        peak = x.clone()
        peak[0] = 2e-5  # RMS is within tolerance
        for invalid in (peak, x + 2e-6, x + float("nan"), x[:1], x + float("inf")):
            self.assertRaises(parity.Mismatch, compare, x, invalid)
        self.assertRaises(parity.Mismatch, compare, x[:0], x[:0])


if __name__ == "__main__":
    unittest.main()
