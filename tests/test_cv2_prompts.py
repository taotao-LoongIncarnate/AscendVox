"""Approved IVR clips use the same take and codecs as the live service."""
import base64
from contextlib import contextmanager
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio.telephony import TelephonyEncoder
from tools import cv2_prompts as prompts


def review(path):
    doc = path.read_text(encoding="utf-8")
    raw = doc.split('id="data">', 1)[1].split("</script>", 1)[0]
    return json.loads(raw)["items"]


class Prompts(unittest.TestCase):
    def test_phone_files_match_stream_and_silence_padding(self):
        pcm = b"\x30\x18\xc5\xe2" * 1200 + b"\x03\x00"
        files, pad = prompts.formats(pcm)
        self.assertEqual(pad, 159)
        with wave.open(io.BytesIO(files["source"])) as original:
            self.assertEqual(original.readframes(original.getnframes()), pcm)
        for codec, silence in (("mulaw", b"\xff"), ("alaw", b"\xd5"), ("pcm_s16le", b"\0\0")):
            encoder = TelephonyEncoder(codec)
            expected = encoder.feed(pcm[:35]) + encoder.feed(pcm[35:]) + encoder.finish()
            if codec == "pcm_s16le":
                with wave.open(io.BytesIO(files["phone"])) as call:
                    self.assertEqual(call.getframerate(), 8000)
                    actual = call.readframes(call.getnframes())
            else:
                actual = files[codec]
            self.assertEqual(actual, expected + silence * pad)
            self.assertEqual(len(actual), 960 * len(silence))

    def test_local_batch_and_prompt_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = root / "rows.jsonl"
            text = "Ama, GH₵35.50. </script><script>x()</script>"
            rows.write_text(json.dumps({"text": text}) + "\n")
            wav = prompts._wav(b"\x85\x16" * 2400, 24000)
            (root / "000000.wav").write_bytes(wav)
            html = root / "review.html"
            self.assertEqual(prompts.prepare(rows, html, audio_dir=root), (1, 0))
            self.assertNotIn("<script>x()", html.read_text())
            result = review(html)[0]
            self.assertEqual((result["id"], result["text"]), ("000000", text))
            self.assertEqual(result["hashes"]["source"], sha256(wav).hexdigest())
            self.assertEqual(base64.b64decode(result["files"]["source"]), wav)

    def test_one_service_call_and_private_metadata(self):
        class Service:
            calls = []

            @contextmanager
            def synthesize(self, **args):
                self.calls.append(args)
                yield iter((b"\x02\x04" * 1800, b"\x04\x01" * 600))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = root / "rows.jsonl"
            row = dict(id="thank-you", voice="internal-voice", text="Thank you.", stream=True,
                       mode="zero_shot", text_language="en", seed=1111)
            rows.write_text(json.dumps(row))
            service = Service()
            out = root / "review.html"
            self.assertEqual(prompts.prepare(rows, out, client=service), (1, 0))
            self.assertEqual(len(service.calls), 1)
            self.assertNotIn("internal-voice", out.read_text())
            self.assertEqual(review(out)[0]["samples"], 2400)
            rows.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                prompts.prepare(rows, root / "duplicate.html", client=service)
            self.assertEqual(len(service.calls), 1)


if __name__ == "__main__":
    unittest.main()
