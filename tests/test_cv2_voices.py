"""Synthetic private voice pack contracts. Optional local CPU frontend round trip."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    idx = sys.argv.index("--stage")
    # The installed-wheel test view points app/ at the verified runtime.
    ROOT = (Path(sys.argv[idx+1]) / "app").resolve(strict=True)
    del sys.argv[idx:idx+2]
sys.path.insert(0, str(ROOT))
from models.cosyvoice2 import voice_pack as pack
from tools import cv2_voices as tool
if (Path(tool.__file__).resolve() != ROOT / "tools/cv2_voices.py"
        or Path(pack.__file__).resolve() != ROOT / "models/cosyvoice2/voice_pack.py"):
    raise SystemExit("Voice pack tests must run against the selected source tree.")

try:
    import torch
    from safetensors.torch import load
    from models.cosyvoice2.frontend import Prompt
except ImportError:
    torch = None


def _option(name):
    if name in sys.argv:
        idx = sys.argv.index(name)
        del sys.argv[idx]
        return Path(sys.argv.pop(idx))


MODEL = _option("--model-dir")
MANIFEST = _option("--voices")
if bool(MODEL) != bool(MANIFEST):
    raise SystemExit("--model-dir and --voices must be provided together")


def private_file(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600), "wb") as f:
        f.write(raw)


def header(raw):
    end = 8 + int.from_bytes(raw[:8], "little")
    return json.loads(raw[8:end]), raw[end:]


def replace_header(raw, mutate):
    table, body = header(raw)
    mutate(table)
    data = json.dumps(table, separators=(",", ":")).encode()
    return reheader(data, body)


def reheader(data, body):
    data += b" " * (-len(data) % 8)
    return len(data).to_bytes(8, "little") + data + body


class Storage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.location = self.root / "test.safetensors"
        self.model = self.root / "model"
        self.model.mkdir()
        self.inventory = SimpleNamespace(root=self.model, files=(), model_id="cv2-"+"3"*64)
        self.manifest = self.root / "voices.json"
        self.sample = {"prompt_wav": "clip.wav", "prompt_text": "confidential-sample 3."}
        self.rows = {"private-id": self.sample}
        self.manifest.write_text(json.dumps(self.rows))

    def reject(self, raw, **kwargs):
        private_file(self.location, raw)
        with self.assertRaises(ValueError):
            pack.read_pack(self.inventory, self.location, **kwargs)


class ManifestTests(Storage):
    def test_manifest_and_duplicates(self):
        rows = tool._manifest(self.manifest)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "confidential-sample three.")
        self.assertEqual(rows[0][2], self.root / "clip.wav")
        self.sample["prompt_text"] = ""  # a speech-only cross-lingual reference
        self.manifest.write_text(json.dumps(self.rows))
        self.assertEqual(tool._manifest(self.manifest)[0][1], "")
        for bad in ({}, {"key": {}}, {"": self.sample}, {" ": self.sample}, {"a\0b": self.sample},
                    {"n"*257: self.sample}, {"é": self.sample, "e\u0301": self.sample},
                    {str(i): self.sample for i in range(pack.MAX_VOICES+1)},
                    {"a": dict(self.sample, unknown=True)}, {"a": dict(self.sample, prompt_text=None)},
                    {"a": dict(self.sample, prompt_text="x"*4097)}):
            self.manifest.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                tool._manifest(self.manifest)
        for raw in (b'{"x":{},"x":{}}', b'{"x":{"prompt_text":1,"prompt_text":2}}',
                    b'{"x":NaN}', b'\xff', b' '*((1 << 20)+1)):
            self.manifest.write_bytes(raw)
            with self.assertRaises(ValueError):
                tool._manifest(self.manifest)

    def test_local_input_only_and_riff_size(self):
        for value in (True, "../voice.wav", "http://example.invalid/sample.wav", "/external.wav",
                      "file:///tmp/clip.wav", r"..\clip.wav", "//host/voice.wav"):
            self.sample["prompt_wav"] = value
            self.manifest.write_text(json.dumps(self.rows))
            with self.assertRaises(ValueError):
                tool._manifest(self.manifest)
        p = self.root / "clip.wav"
        p.write_bytes(b"RIFF" + b"\0"*100)
        with self.assertRaises(ValueError):
            tool._audio(p)
        p.unlink()
        p.symlink_to(self.manifest)
        with self.assertRaises((OSError, ValueError)):
            tool._audio(p)

    def test_paths_permissions_and_size_limits(self):
        link = self.root / "alias"
        link.symlink_to(self.root, target_is_directory=True)
        for path in (self.model / "out.safetensors", ROOT / "out.safetensors", self.model / "../out.safetensors",
                     self.root / "out.pt", link / "out.safetensors"):
            with self.assertRaises(ValueError):
                pack.pack_path(self.inventory, path)
        self.location.symlink_to(self.manifest)
        with self.assertRaises(ValueError):
            pack.read_pack(self.inventory, self.location)
        self.location.unlink()
        os.mkfifo(self.location)
        with self.assertRaises(ValueError):
            pack.read_pack(self.inventory, self.location)
        self.location.unlink()
        os.link(self.manifest, self.location)
        with self.assertRaises(ValueError):
            pack._read_regular(self.location, pack.MAX_BYTES)
        self.location.unlink()
        private_file(self.location, b"x")
        self.location.chmod(0o644)
        with self.assertRaises(ValueError):
            pack._read_regular(self.location, pack.MAX_BYTES, private=True)
        self.location.chmod(0o600)
        with self.location.open("r+b") as f:
            f.truncate(pack.MAX_BYTES+1)
        with self.assertRaises(ValueError):
            pack.read_pack(self.inventory, self.location)
        for data in (b"", b"not a pack", b"\x80\x04not-pickle", b"\xff"*64,
                     (8).to_bytes(8, "little")+b"x"*8):
            with self.assertRaises(ValueError):
                pack._header(self.inventory, data)


@unittest.skipUnless(torch, "requires local CPU torch and safetensors")
class PackTests(Storage):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        super().setUp()
        v = torch.ones(1, 192)
        self.prompt = Prompt((0, 151935), (0, 6560), torch.arange(320.).reshape(1, 4, 80), v)
        self.cross = Prompt((), self.prompt.speech, self.prompt.mel, v)
        self.sft = Prompt((), (), torch.empty(1, 0, 80), v)
        self.prompts = {"私有示例": self.prompt, "private-2": self.cross, "private-3": self.sft}
        buffer = io.BytesIO()
        self.digest = pack.save_pack(self.inventory, self.prompts, buffer)
        self.raw = buffer.getvalue()

    def test_unreadable_reference_is_a_request_error(self):
        try:
            import soundfile
        except ImportError:
            self.skipTest("file input needs soundfile")
        from models.cosyvoice2.frontend import _read
        from sdk.cosyvoice2 import _with_audio

        with self.assertRaisesRegex(ValueError, "^unreadable reference audio$"):
            _with_audio(_read, io.BytesIO(b"corrupt recording"))

    def test_compatible_deterministic_roundtrip(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), self.digest)
        table, _ = header(self.raw)
        for name in self.prompts:
            self.assertNotIn(name, json.dumps(table, ensure_ascii=False))
        self.assertEqual(len(load(self.raw)), 5*len(self.prompts))
        with tool._new_file(self.location) as stream:
            self.assertEqual(pack.save_pack(self.inventory, self.prompts, stream), self.digest)
        self.assertEqual(self.raw, self.location.read_bytes())
        self.assertEqual(stat.S_IMODE(self.location.stat().st_mode), 0o600)
        self.location.chmod(0o400)
        with patch("torch.load", side_effect=AssertionError), patch("safetensors.torch.load_file",
                side_effect=AssertionError), patch("models.cosyvoice2.frontend.AcousticFrontend",
                side_effect=AssertionError):
            with torch.device("meta"):
                result = pack.read_pack(self.inventory, self.location, sha256=self.digest)
        self.assertEqual(list(result), list(self.prompts))
        for name, p in self.prompts.items():
            other = result[name]
            self.assertEqual(other.text, p.text)
            self.assertEqual(other.speech, p.speech)
            self.assertTrue(torch.equal(other.mel, p.mel) and torch.equal(other.embedding, p.embedding))
        first, second = list(result.values())[:2]
        first.mel.zero_()
        self.assertTrue(torch.equal(second.mel, self.cross.mel))

    def test_sdk_subset_fresh_registry_and_atomic_conflict(self):
        from threading import Lock
        from sdk.cosyvoice2 import CosyVoice2

        def registry(voices):
            model = CosyVoice2.__new__(CosyVoice2)
            model._lock, model._closed = Lock(), False
            model.inventory, model._voices = self.inventory, voices.copy()
            return model

        source = registry(self.prompts)
        names = list(self.prompts)[:2]
        digest = source.save_voice_pack(self.location, names)
        target = registry({})
        with patch("models.cosyvoice2.frontend.AcousticFrontend", side_effect=AssertionError):
            self.assertEqual(target.load_voice_pack(self.location, sha256=digest), 2)
            self.assertEqual(target.list_available_spks(), names)
            for k in names:
                a = target._prompt(k, "", None, True)
                b = self.prompts[k]
                self.assertEqual(a.text, b.text)
                self.assertEqual(a.speech, b.speech)
                self.assertTrue(torch.equal(a.mel, b.mel) and torch.equal(a.embedding, b.embedding))
        overlap = registry({names[1]: self.sft})
        with self.assertRaises(ValueError):
            overlap.load_voice_pack(self.location, sha256=digest)
        self.assertEqual(overlap.list_available_spks(), names[1:])
        self.assertIs(overlap._voices[names[1]], self.sft)

    def test_refuse_mutated_or_invalid_prompts(self):
        for bad in ({}, {"bad": None}, {"bad\nname": self.sft}, {" ": self.sft},
                    {"é": self.prompt, "e\u0301": self.prompt},
                    {str(i): self.sft for i in range(pack.MAX_VOICES+1)},
                    {"x": Prompt((1,), (), self.sft.mel, self.sft.embedding)},
                    {"x": Prompt((), (), self.sft.mel.double(), self.sft.embedding)}):
            with self.assertRaises(ValueError):
                pack.save_pack(self.inventory, bad, io.BytesIO())
        self.prompt.mel[0, 1, 0] = float("nan")
        with self.assertRaises(ValueError):
            pack.save_pack(self.inventory, self.prompts, io.BytesIO())
        occupied = io.BytesIO(b"unchanged")
        with self.assertRaises(ValueError):
            pack.save_pack(self.inventory, {"v": self.sft}, occupied)
        self.assertEqual(occupied.getvalue(), b"unchanged")

    def test_frontend_check_before_engine_start(self):
        private_file(self.location, self.raw)
        pack.check_frontend(self.location, self.digest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pack.check_frontend(self.location, "0"*64)
        with patch.object(pack, "_frontend", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "original voices.json"):
                pack.check_frontend(self.location, self.digest)

    def test_truncation_and_independent_pins(self):
        for raw in (self.raw[:-1], self.raw[:8], self.raw + b"x",
                    self.raw[:-1]+bytes([self.raw[-1] ^ 1]), b"\0"*8+self.raw[8:]):
            self.reject(raw)
        for expected in (self.digest.upper(), "0"*64, True, ""):
            self.reject(self.raw, sha256=expected)
        private_file(self.location, self.raw)
        with self.assertRaisesRegex(ValueError, "model or frontend"):
            pack.read_pack(SimpleNamespace(root=self.model, model_id="cv2-"+"4"*64), self.location)
        with patch.object(pack, "PROMPT_ABI", "incompatible"):
            with self.assertRaisesRegex(ValueError, "model or frontend"):
                pack.read_pack(self.inventory, self.location)

    def test_strict_header_before_deserialization(self):
        with patch("safetensors.torch.load", side_effect=AssertionError):
            for mutate in (
                lambda h: h["__metadata__"].update(unknown="x"),
                lambda h: h["__metadata__"].update(schema="other"),
                lambda h: h["__metadata__"].update(frontend="0"*64),
                lambda h: h["__metadata__"].update(rows=True),
                lambda h: h["__metadata__"].update(rows="01"),
                lambda h: h["__metadata__"].update(rows="129"),
                lambda h: h.pop("1.text"),
                lambda h: h.update(extra=h["0.text"]),
                lambda h: h["0.mel"].update(dtype="F16"),
                lambda h: h["0.text"].update(dtype="U32"),
                lambda h: h["0.speech"].update(shape=[751]),
                lambda h: h["0.text"].update(shape=[1025]),
                lambda h: h["0.mel"].update(shape=[1, 4, 2**60]),
                lambda h: h["0.mel"].update(shape=[True, 4, 80]),
                lambda h: h["0.embedding"].update(shape=[192]),
                lambda h: h["0.embedding"].update(extra="x"),
                lambda h: h["0.embedding"].update(data_offsets=[False, 768]),
                lambda h: h["0.embedding"].update(data_offsets=[1, 769]),
                lambda h: h["1.name"].update(data_offsets=[0, 9]),
            ):
                self.reject(replace_header(self.raw, mutate))
            table, body = header(self.raw)
            self.reject(reheader(b'{"0.name":{},' + json.dumps(table).encode()[1:], body))

    def test_even_well_checksummed_bad_contents_are_refused(self):
        for mutate in (
            lambda v: v.update({"1.name": v["0.name"].clone()}),
            lambda v: v["0.name"].fill_(255),
            lambda v: v["0.name"].fill_(0),
            lambda v: v["0.text"].fill_(-1),
            lambda v: v["0.speech"].fill_(6561),
            lambda v: v["0.text"].fill_(151936),
            lambda v: v["0.mel"].fill_(float("nan")),
            lambda v: v["0.embedding"].zero_(),
            lambda v: v["0.embedding"].fill_(float("inf")),
            lambda v: v.update({"2.text": torch.tensor([1], dtype=torch.int32)}),
        ):
            tensors = load(self.raw)
            mutate(tensors)
            self.reject(pack._container(tensors, dict(pack._identity(self.inventory), rows="3")))

    def test_prepare_threads_match_and_restore_even_on_error(self):
        argv = ["--model-dir", str(self.model), "--voices", str(self.manifest), "--output", str(self.location)]
        previous = torch.get_num_threads()
        observed = []
        def capture(*a, **kw):
            observed.append(torch.get_num_threads())
            raise ValueError("failure")
        with redirect_stderr(io.StringIO()), patch.object(tool, "prepare", side_effect=capture):
            for option in ([], ["--threads", "2"]):
                self.assertEqual(tool.main(argv + option), 1)
                self.assertEqual(torch.get_num_threads(), previous)
            for bad in ("0", "-1", "65", "1.5"):
                self.assertRaises(SystemExit, tool.main, argv + ["--threads", bad])
        self.assertEqual(observed, [1, 2])

    def test_cli_private_no_overwrite_and_cleanup(self):
        def run(status):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                result = tool.main(["--model-dir", str(self.model), "--voices", str(self.manifest),
                                    "--output", str(self.location)])
            self.assertEqual(result, status)
            for value in ("private-id", "confidential-sample", "private-2", "clip.wav", str(self.root)):
                self.assertNotIn(value, out.getvalue()+err.getvalue())
            self.assertEqual(list(self.root.glob(".av-*.part")), [])
            if not status:
                info = json.loads(out.getvalue())
                self.assertEqual(set(info), {"schema", "model_id", "rows", "bytes", "sha256"})
                self.assertEqual(info["sha256"], self.digest)
        with patch.object(tool, "inspect_model", return_value=self.inventory):
            with patch.object(tool, "_extract", side_effect=RuntimeError("private-id confidential-sample clip.wav")):
                run(1)
                self.assertFalse(self.location.exists())
            with patch.object(tool, "_extract", return_value=self.prompts) as build:
                run(0)
                run(1)
                build.assert_called_once()
                self.assertEqual(self.location.read_bytes(), self.raw)


@unittest.skipUnless(MODEL and torch, "requires --model-dir, --voices and local CPU dependencies")
class RealVoices(unittest.TestCase):
    def test_optional_local_roundtrip(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "voices.safetensors"
            info = tool.prepare(MODEL, MANIFEST, p)
            inventory = tool.inspect_model(MODEL)
            with patch("models.cosyvoice2.frontend.AcousticFrontend", side_effect=AssertionError), \
                    patch("torch.load", side_effect=AssertionError):
                loaded = pack.read_pack(inventory, p, sha256=info["sha256"])
            self.assertEqual(len(loaded), info["rows"])
            buf = io.BytesIO()
            self.assertEqual(pack.save_pack(inventory, loaded, buf), info["sha256"])
            self.assertTrue(buf.getvalue() == p.read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
