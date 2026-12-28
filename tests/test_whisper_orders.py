"""Exercise the unified SDK against the Direct listener. Only the NPU controller is simulated."""
from io import BytesIO
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
INSTALLED = "--installed" in sys.argv
if INSTALLED:
    sys.argv.remove("--installed")
else:
    sys.path.insert(0, str(ROOT))

import ascendvox as av


class Orders(unittest.TestCase):
    def test_existing_model_identity_partial_failure_and_service_lifetime(self):
        if INSTALLED:
            self.assertTrue(Path(av.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()))
        case = runpy.run_path(str(ROOT / "tests/test_order_http.py"))["HTTPOrders"]()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.start("--language", "en", "--max-batch", "4")
        key = "wsp-" + "1" * 64

        def connect(identity):
            return av.open_client("whisper", protocol="orders", port=case.port, expected_id=identity, timeout=10)

        with patch("subprocess.Popen", side_effect=AssertionError("unexpected service launch")):
            with self.assertRaisesRegex(RuntimeError, "model"):
                connect("wsp-" + "2" * 64)
            with connect(key) as client:
                self.assertFalse(client.health()["warmed"])
                stream = BytesIO(case.wav)
                rows = list(client.transcribe_many([case.case.wav[0], b"broken", stream], workers=2,
                                                   languages=["ig", "en", "en"], return_exceptions=True))
                self.assertFalse(stream.closed)
                self.assertEqual((rows[1].status, rows[1].code), (422, "invalid_wav"))
                receipts = [rows[i][1] for i in (0, 2)]
                self.assertEqual([(r.model_id, r.language, r.timestamp_basis) for r in receipts],
                                 [(key, "ig", "audio_slices"), (key, "en", "audio_slices")])
                self.assertNotEqual(receipts[0].request_id, receipts[1].request_id)
            with connect(key) as peer:
                self.assertTrue(peer.health()["warmed"])
                segments, info = peer.transcribe(case.wav)
                self.assertEqual((segments[0].start_sample, info.language), (0, "en"))
        self.assertEqual(case.stop()["receipt"]["reported"], 3)


if __name__ == "__main__":
    unittest.main()
