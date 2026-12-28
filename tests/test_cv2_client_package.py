"""Build the standalone TTS wheel offline. Only synthetic loopback requests leave the test process."""
from base64 import urlsafe_b64encode
import csv
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from deployment.cosyvoice2 import client, package
from deployment.cosyvoice2.verify import digest, listing, verify
from test_cv2_client import PCM, running

WHEEL = "ascendvox_tts-0.15.0-py3-none-any.whl"
PIN = "d6f27fd33abee2f87dc24da52f5b79589a34d07cf9b01d28cfa6ac3743d2da11"
DIST = "ascendvox_tts-0.15.0.dist-info"
IMPORT = """
from importlib.metadata import version
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import ascendvox_tts
from ascendvox_tts import PCMStream, TTSClient, TTSClientError, telephony_frames, SpokenKeypad, SpokenAmount

assert version("ascendvox-tts") == "0.15.0"
assert ascendvox_tts.preview_text("NGN2.5k", text_language="en-NG") == "two thousand, five hundred naira"
assert Path(ascendvox_tts.__file__).is_relative_to(sys.argv[1])
bank = SpokenKeypad({"0": bytes((0, 4, 0, 252))*1200})
assert all(len(frame) == 160 for frame in telephony_frames(bank.telephony("00")))
terms = dict.fromkeys(("1", "pesewa"), bytes((0, 4, 0, 252))*1200)
money = SpokenAmount(terms, currency="GHS")
assert money.plan(minor_units=1) == (("1", "pesewa"),)
assert next(telephony_frames(money.telephony(minor_units=1)))
client = TTSClient(sys.argv[2], token_file=sys.argv[3], timeout=5)
assert client.preview_text("sample")["segments"] == [{"text": "sample", "tokens": 2}]
with client.synthesize("sample", voice="demo") as packets:
    assert isinstance(packets, PCMStream)
    content = b"".join(packets)
    assert packets.complete and packets.frames == 8
assert client.save_wav("sample", sys.argv[4], voice="demo") == 8
raw = Path(sys.argv[4]).read_bytes()
with client.convert_voice(raw, raw) as audio:
    assert b"".join(audio) == content and audio.complete
with client.convert_voice(raw, raw, codec="alaw") as audio:
    assert len(b"".join(audio)) == 3 and audio.complete and audio.sample_rate == 8000
with client.synthesize_reference("sample", wav=raw, mode="cross_lingual", codec="pcm_s16le") as audio:
    assert len(b"".join(audio)) == 6 and audio.complete and audio.sample_width == 2
with client.telephony("sample", voice="demo") as calls:
    assert len(b"".join(telephony_frames(calls))) == 160 and calls.sample_rate == 8000 and calls.complete
with client.duplex("first", voice="demo") as stream:
    stream.send("second", final=True)
    assert b"".join(stream.audio()) == content
with client.duplex("first", voice="demo", codec="alaw", text_language="en-NG") as call:
    call.send("second", final=True)
    audio = call.audio()
    assert audio.sample_rate == 8000 and audio.sample_width == 1
    assert len(b"".join(telephony_frames(audio))) == 160
try:
    client.synthesize("bad", voice="demo", speed=2.)
except TTSClientError as exc:
    assert str(exc) == "invalid_speed"
else:
    raise AssertionError
assert not {"sdk", "models", "core", "tools", "kernels", "torch", "torch_npu", "numpy"} & sys.modules.keys()
"""


class Wheel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.package = self.root / "release"
        self.out = self.root / "wheel"
        self.expected = package.build(self.package)

    def build(self):
        return client.build(self.package, self.out, expected=self.expected)

    def test_pinned_bytes_contents_and_record(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError):
            self.assertEqual(self.build(), PIN)
            other = self.root / "other"
            self.assertEqual(client.build(self.package, other, expected=self.expected), PIN)
        path = self.out / WHEEL
        self.assertEqual(digest(path), PIN)
        self.assertEqual(path.read_bytes(), (other / WHEEL).read_bytes())
        self.assertEqual(list(self.out.iterdir()), [path])
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        names = {"ascendvox_tts/" + name + ".py" for name in ("__init__", "_duplex", "_files", "_requests", "reading", "tts_frames", "tts_order", "keypad", "telephony")}
        names.update(DIST + "/" + name for name in ("METADATA", "WHEEL", "RECORD"))
        with zipfile.ZipFile(path) as z:
            self.assertCountEqual(z.namelist(), names)
            self.assertIsNone(z.testzip())
            for entry in z.infolist():
                self.assertEqual(entry.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(entry.external_attr >> 16, 0o100644)
                self.assertEqual(entry.compress_type, zipfile.ZIP_STORED)
            metadata = BytesParser().parsebytes(z.read(DIST + "/METADATA"))
            self.assertEqual(metadata["Name"], "ascendvox-tts")
            self.assertEqual(metadata["Version"], "0.15.0")
            self.assertEqual(metadata["Requires-Python"], ">=3.11")
            self.assertNotIn("Requires-Dist", metadata)
            self.assertIn(b"Tag: py3-none-any\n", z.read(DIST + "/WHEEL"))
            record = DIST + "/RECORD"
            rows = list(csv.reader(z.read(record).decode("ascii").splitlines()))
            self.assertCountEqual([row[0] for row in rows], names)
            self.assertEqual(rows[-1], [record, "", ""])
            for name, pin, length in rows[:-1]:
                data = z.read(name)
                expected = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                self.assertEqual((pin, length), ("sha256=" + expected, str(len(data))))
            for source, module in client._MODULES.items():
                raw = (self.package / "app" / source).read_bytes()
                if module == "__init__.py":
                    raw = raw.replace(b"from audio.keypad import SpokenKeypad", b"from .keypad import SpokenKeypad")
                    raw = raw.replace(b"from models.cosyvoice2.reading import preview_text",
                                      b"from .reading import preview_text")
                    raw = raw.replace(b"from models.cosyvoice2.requests import decode_request",
                                      b"from ._requests import decode_request")
                    raw = raw.replace(b"from offline import tts_order as _orders", b"from . import tts_order as _orders")
                    raw = raw.replace(b"from tools import cv2_duplex_client as _duplex", b"from . import _duplex")
                self.assertEqual(z.read("ascendvox_tts/" + module), raw)

    def test_isolated_cli_build_and_loopback(self):
        args = [sys.executable, "-I", "-B", "-S", ROOT / "deployment/cosyvoice2/client.py",
                "--package", self.package, "--output", self.out]
        settings = dict(capture_output=True, timeout=20, cwd=self.root)
        self.assertNotEqual(subprocess.run(args, **settings).returncode, 0)
        self.assertFalse(self.out.exists())
        result = subprocess.run([*args, "--expect", self.expected], check=True, **settings)
        self.assertEqual((result.stdout.strip(), result.stderr), (PIN.encode(), b""))
        path = self.out / WHEEL
        self.assertEqual(digest(path), PIN)
        token = self.root / "synthetic"
        token.write_bytes(b"fixture-only\n")
        extracted = self.root / "site"
        with zipfile.ZipFile(path) as z:
            z.extractall(extracted)
        with running(token_file=token, cosyvoice_api=True) as (url, model):
            for i, isolated in enumerate((path, extracted)):
                wav = self.root / f"{i}.wav"
                done = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", IMPORT,
                                       isolated, url, token, wav], **settings)
                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))
                with wave.open(str(wav)) as f:
                    self.assertEqual(f.getparams()[:4], (1, 2, 24000, 8))
                    self.assertEqual(f.readframes(8), PCM*2)
            self.assertEqual(len(model.calls), 16)
        self.assertEqual(verify(self.package, self.expected), self.expected)

    def test_external_identity_and_full_verification_required(self):
        for bad in (None, "", "0"*64, "A"*64, self.expected + "\n"):
            self.assertRaises(ValueError, client.build, self.package, self.out, expected=bad)
        for name in ("README.md", "app/sdk/tts_client.py", "app/models/cosyvoice2/engine.py"):
            path = self.package / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"\n")
            self.assertRaises(ValueError, self.build)
            path.write_bytes(raw)
        (self.package / "extra").write_bytes(b"extra")
        self.assertRaises(ValueError, self.build)
        self.assertFalse(self.out.exists())

    def rehash(self, name, *, remove=False):
        path = self.package / name
        runtime = self.package / "runtime.sha256"
        manifest = self.package / "SHA256SUMS"
        entries, pins = listing(runtime), listing(manifest)
        if remove:
            path.unlink()
            del entries[name], pins[name]
        else:
            path.write_bytes(path.read_bytes() + b"\nraise AssertionError\n")
            entries[name] = pins[name] = digest(path)
        runtime.write_bytes(package.rows(entries))
        pins["runtime.sha256"] = digest(runtime)
        manifest.write_bytes(package.rows(pins))
        self.expected = verify(self.package, digest(manifest))

    def test_rehashed_unregistered_client_rejected(self):
        self.rehash("app/sdk/tts_client.py")
        self.assertRaisesRegex(ValueError, "unreviewed", self.build)
        self.assertFalse(self.out.exists())

    def test_rehashed_incomplete_package_rejected(self):
        self.rehash("app/serving/tts.py", remove=True)
        self.assertRaisesRegex(ValueError, "complete", self.build)
        self.assertFalse(self.out.exists())

    def test_invalid_import_rewrites(self):
        code = (self.package / "app/sdk/tts_client.py").read_bytes()
        line = b"from tools import cv2_duplex_client as _duplex\n"
        for changed in (code.replace(line, b""), code + line, code.replace(line, b"if True:\n    " + line),
                        code.replace(line, line.rstrip() + b"  # changed\n")):
            self.assertRaises(ValueError, client._relocate, changed)
        moved = client._relocate(code)
        for extra in (b"from tools import another\n", b"import torch\n", b"from . import unknown\n"):
            self.assertRaises(ValueError, client._check_imports, "__init__.py", moved + extra)

    def test_recheck_input_snapshot_and_output_bytes(self):
        with patch.object(package, "read", return_value=b"changed after release verification"):
            self.assertRaisesRegex(ValueError, "changed", self.build)
        with patch.object(client, "digest", return_value="a"*64):
            self.assertRaisesRegex(ValueError, "readback", self.build)
        self.assertEqual(list(self.root.iterdir()), [self.package])

    def test_no_overwrite_including_competing_empty_directory(self):
        self.out.mkdir()
        self.assertRaises(ValueError, self.build)
        self.out.rmdir()
        self.out.symlink_to(self.package)
        self.assertRaises(ValueError, self.build)
        self.out.unlink()
        self.assertRaises(ValueError, client.build, self.package, self.package / "wheel", expected=self.expected)
        install = client._install

        def competing(*args):
            self.out.mkdir()
            return install(*args)

        with patch.object(client, "_install", competing):
            self.assertRaisesRegex(ValueError, "publish", self.build)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertFalse(list(self.root.glob(".cv2-client-*")))

    def test_optional_verified_dependency_files_do_not_enter_the_wheel(self):
        cache, full = self.root / "cache", self.root / "full"
        cache.mkdir()
        dependency = cache / "unused-1.0-py3-none-any.whl"
        dependency.write_bytes(b"synthetic dependency, must never be installed or executed")
        with patch.object(package, "dependencies", return_value={dependency.name: digest(dependency)}):
            identity = package.build(full, [cache])
        self.assertEqual(client.build(full, self.out, expected=identity), PIN)
        (full / "wheels" / dependency.name).write_bytes(b"changed")
        self.assertRaises(ValueError, client.build, full, self.root / "out", expected=identity)


if __name__ == "__main__":
    unittest.main()
