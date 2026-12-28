"""Exercise paired screening with local generated PCM and an in-memory stand-in for UTMOS."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_naturalness as check


class Screening(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_verify_before_using_or_publishing(self):
        data = b"example"
        pin = check.hashlib.sha256(data).hexdigest()
        with patch.object(check, "PIN", pin), patch.object(check, "SIZE", len(data)):
            with patch.object(check, "urlopen", return_value=io.BytesIO(data[:-1])):
                with self.assertRaises(ValueError):
                    check.model_path(self.root, True)
                self.assertFalse(list(self.root.iterdir()))
            with patch.object(check, "urlopen", return_value=io.BytesIO(data)) as get:
                path = check.model_path(self.root, True)
                self.assertEqual(check.model_path(self.root), path)
                get.assert_called_once()
            path.write_bytes(data[::-1])
            with self.assertRaisesRegex(ValueError, "digest"):
                check.model_path(self.root)

    @unittest.skipIf(check.np is None, "requires NumPy")
    def test_wave_pairs_preserve_tail_and_omit_private_labels(self):
        n = check.RATE
        pairs, calls = [], []

        def wav(value, count):
            path = self.root / f"private-{value}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, n, 0, "NONE", "not compressed"))
                out.writeframes(value.to_bytes(2, "little") * count)
            return {"wav": path.name}

        def predict(x):
            calls.append(len(x))
            return float(x[0])

        a, b, c, d = wav(1, n), wav(2, 10*n), wav(3, n-1), wav(4, 10*n+1)
        for i, (left, right) in enumerate(((a, b), (b, b), (c, a), (d, b))):
            pairs.append(json.dumps(dict(id=f"private-{i}", language="en-NG", candidate=left, baseline=right)))
        path = self.root / "pairs.jsonl"
        path.write_text("\n".join(pairs))
        result = check.evaluate(path, predict)
        self.assertNotIn("private", json.dumps(result))
        self.assertFalse(result["quality_approved"])
        group, = result["groups"]
        self.assertEqual(group["under_1s"], 1)
        self.assertEqual(group["whole"]["delta_mean"], -.5)
        self.assertEqual(group["whole"]["listen_first"], [1])
        self.assertEqual(group["windowed"]["delta_mean"], 2)
        self.assertEqual(calls, [n, 10*n, 5*n+1, 5*n])
        path.write_text("\n".join(pairs + [pairs[0]]))
        with self.assertRaisesRegex(ValueError, "row 5"):
            check.evaluate(path, predict)


if __name__ == "__main__":
    unittest.main()
