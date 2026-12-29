"""Offline release and target-stack contracts, including deliberately bad inputs."""
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import descriptor, extras, plan
from tools.get_release import fetch, release
from tools.inference_stack import arm_pins, host, lock, pins_for
from tools.release_sdk import inventory, selections, stage


class SDKRelease(unittest.TestCase):
    def test_component_dependency_sets_and_expected_conflicts(self):
        names = ["whisper", "cosyvoice2", "parakeet", "nemotron", "canary"]
        together = pins_for(names, "ascend")
        for key in ("torch", "torchaudio", "torch-npu"):
            self.assertEqual(together[key][0], "2.9.0")
        self.assertIn("tornado", together)
        self.assertNotIn("getopt", together)
        self.assertIn("sentencepiece", together)
        self.assertNotIn("torchaudio", arm_pins("whisper"))
        self.assertNotIn("sentencepiece", arm_pins("cosyvoice2"))
        self.assertNotIn("transformers", arm_pins("parakeet"))
        self.assertEqual(pins_for(names[2:], "cpu"), pins_for(["nemotron"], "cpu"))
        with self.assertRaisesRegex(ValueError, "separate environments"):
            pins_for(names[:2], "cpu")
        self.assertEqual(lock(together), lock(pins_for(reversed(names), "ascend")))
        with patch("platform.machine", return_value="x86_64"), self.assertRaisesRegex(ValueError, "aarch64"):
            host("ascend", together)

    def test_reject_duplicate_dependencies_and_extra_collisions(self):
        spec = descriptor(ROOT, "cosyvoice2")[1]
        self.assertIn("torchaudio==2.7.1", extras({"t": spec}, "t")["cpu"])
        self.assertIn("torchaudio==2.9.0", extras({"t": spec}, "t")["ascend"])
        with self.assertRaisesRegex(ValueError, "ambiguous dependency"):
            extras({"t": spec, "t_cpu": spec}, None)
        spec["profiles"]["ascend"].append("Torch_NPU==2.9.0")
        with self.assertRaisesRegex(ValueError, "duplicate dependency"):
            extras({"t": spec}, "t")

    def test_only_expected_distributions_are_required(self):
        names, groups = selections({"component": "canary"})
        self.assertEqual(names, ["canary"])
        self.assertEqual(set(groups), {"core", "library-fastconformer", "provider-canary"})
        names, groups = selections({"models": "parakeet"})
        self.assertEqual(names, ["parakeet"])
        self.assertEqual(set(groups), {"core", "library-fastconformer", "library-transducer",
                                       "provider-parakeet", "bundle"})
        self.assertEqual(groups["bundle"][1], "standalone/parakeet")
        self.assertEqual(list(selections({"component": "core"})[1]), ["core"])
        core = plan(ROOT, {"component": "core"}).project
        self.assertEqual(core["license"], "MIT")
        self.assertTrue(core["urls"]["Source"].startswith("https://github.com/"))

    def test_public_download_verification_never_overwrites_or_follows_links(self):
        self.assertEqual(set(release("v0.1.0.dev1")["assets"]), {"whisper", "cosyvoice2", "parakeet", "nemotron", "canary", "source"})
        self.assertEqual(set(release()["assets"]), {"whisper", "cosyvoice2", "parakeet", "nemotron", "canary",
                                                    "sdk", "direct", "voice", "nvidia-speech"})
        with self.assertRaises(ValueError):
            release("../version")
        item = dict(name="example.whl", bytes=3, sha256=sha256(b"abc").hexdigest())
        data = {"assets": {"example": item}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = root / "example.whl"
            path.write_bytes(b"abc")
            self.assertEqual(fetch(data, "example", root, offline=True), path)
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                fetch(data, "example", root)
            self.assertEqual(path.read_bytes(), b"bad")
            path.unlink()
            path.symlink_to(root / "missing")
            with self.assertRaisesRegex(ValueError, "linked"):
                fetch(data, "example", root)
            with self.assertRaisesRegex(ValueError, "links"):
                inventory(root)

    def test_staging_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            output = root / "staged"
            settings = {"component": "core"}
            with self.assertRaises(ValueError):
                stage(settings, output, builds=root)
            self.assertFalse(output.exists())
            output.mkdir()
            marker = output / "keep"
            marker.write_text("unchanged")
            with self.assertRaises(ValueError):
                stage(settings, output, builds=root)
            self.assertEqual(marker.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
