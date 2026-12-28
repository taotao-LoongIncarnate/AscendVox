"""CPU-only CosyVoice 2 export tests. No registry, Docker daemon or hardware required."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import package
from deployment.cosyvoice2.verify import listing, verify


class Release(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.out = self.folder / "runtime"

    def test_reproducible_isolated_export(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError):
            identity = package.build(self.out)
            self.assertEqual(package.build(self.folder / "again"), identity)
        self.assertEqual(verify(self.out, identity), identity)
        self.assertRaises(ValueError, verify, self.out, "0" * 64)
        self.assertRaises(ValueError, verify, self.out, wheels=True)
        files = listing(self.out / "SHA256SUMS")
        runtime = listing(self.out / "runtime.sha256")
        self.assertTrue(all("licenses/" + name in files for name in package.LICENSES))
        self.assertTrue(all("app/" + name in runtime for name in package.MINIMUM))
        # Include non-Python assets explicitly for restrictive Docker contexts.
        rules = (self.out / ".dockerignore").read_text().splitlines()
        for name in runtime:
            if not name.endswith(".py"):
                self.assertIn("!" + name, rules)
        inventory = package.manifest()
        for name, pin in runtime.items():
            if name == "entrypoint.sh":
                continue
            self.assertTrue(name == "app/tools/cv2_studio.html" or
                            name.startswith("app/") and name.endswith(".py"))
            rel = name[4:]
            self.assertTrue(rel in package.FIXED or rel.startswith(("core/", "models/cosyvoice2/", "evaluation/tts_")))
            self.assertEqual(pin, inventory[rel])
        self.assertNotIn("app/sdk/whisper.py", files)
        self.assertNotIn("app/models/whisper/adapter.py", files)
        self.assertNotIn("package.py", files)

    def test_independent_verifier_and_cli(self):
        identity = package.build(self.out)
        for command in (
            [sys.executable, "-I", "-B", "-S", package.HERE / "verify.py", self.out, "--expect", identity],
            ["bash", "../deploy.sh", "verify", "--expect", identity],
            ["bash", "../deploy.sh", "local", "--help"],
            ["bash", "../deploy.sh", "local", "optimize", "--help"],
            ["bash", "-n", "../deploy.sh"],
            ["bash", "-n", "../entrypoint.sh"],
            [sys.executable, "-E", "-B", "-S", "-m", "sdk.cosyvoice2", "serve", "--help"],
            [sys.executable, "-E", "-B", "-S", "-m", "benchmarks.tts", "--help"],
            [sys.executable, "-E", "-B", "-S", "-m", "evaluation.tts_quality", "--help"],
            *([sys.executable, "-I", "-B", "-S", f"tools/cv2_{name}.py", "--help"]
              for name in ("convert", "import", "dequant", "fetch", "calibrate", "tune", "prepare", "optimize")),
            [sys.executable, "-E", "-B", "-S", "-c",
             "import serving.tts, offline.tts, core.batching.streams, sdk.cosyvoice2"],
        ):
            subprocess.run(command, cwd=self.out / "app", check=True, timeout=15, capture_output=True)
        self.assertEqual(verify(self.out), identity)

    def test_corruption_and_unlisted_files(self):
        package.build(self.out)
        item = self.out / "app/sdk/cosyvoice2.py"
        original = item.read_bytes()
        item.write_bytes(original + b"\n")
        self.assertRaises(ValueError, verify, self.out)
        item.unlink()
        self.assertRaises(ValueError, verify, self.out)
        item.symlink_to(ROOT / "sdk/cosyvoice2.py")
        self.assertRaises(ValueError, verify, self.out)
        item.unlink()
        item.write_bytes(original)
        other = self.out / ".hidden"
        other.write_bytes(b"extra")
        self.assertRaises(ValueError, verify, self.out)
        other.unlink()
        other.mkdir()
        self.assertRaises(ValueError, verify, self.out)
        other.rmdir()
        verify(self.out)

    def test_no_overwrite_or_checkout_writes(self):
        self.out.mkdir()
        self.assertRaises(ValueError, package.build, self.out)
        self.assertRaises(ValueError, package.build, ROOT / "no-release-in-source-tree")
        alias = self.folder / "alias"
        alias.symlink_to(ROOT, target_is_directory=True)
        self.assertRaises(ValueError, package.build, alias / "no-release-in-source-tree")
        self.assertEqual(list(self.out.iterdir()), [])

    def test_unsafe_inventory(self):
        pin = "0" * 64
        for name in ("../model", "/tmp/x", "./app/code", "a//b", "a\\b"):
            self.out.write_text(f"{pin}  {name}\n")
            self.assertRaises(ValueError, listing, self.out)
        self.out.write_text(f"{pin}  app/code\n" * 2)
        self.assertRaises(ValueError, listing, self.out)

    def test_source_rules(self):
        inventory = package.manifest()
        inventory["sdk/cosyvoice2.py"] = "0" * 64
        self.assertRaises(ValueError, package.sources, ROOT, inventory)
        tmp = self.folder / "checkout"
        (tmp / "deployment").mkdir(parents=True)
        names = {name: name for name in package.MINIMUM}
        for name in names:
            path = tmp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"# sample\n")
        pins = {k: sha256(b"# sample\n").hexdigest() for k in names}
        layout = tmp / "deployment/layout.json"
        layout.write_text(json.dumps(names))
        package.sources(tmp, pins)
        names["sdk/cosyvoice2.py"] = "../unreviewed.py"
        layout.write_text(json.dumps(names))
        self.assertRaises(ValueError, package.sources, tmp, pins)
        names.pop("sdk/cosyvoice2.py")
        layout.write_text(json.dumps(names))
        self.assertRaises(ValueError, package.sources, tmp, pins)

    def test_arm64_dependency_lock(self):
        pins = package.dependencies()
        names = dict(package.wheel(k) for k in pins)
        self.assertTrue(package.BASE | package.EXTRA <= names.keys())
        self.assertEqual(len(names), len(pins))
        for name in ("torch", "torchaudio", "torch-npu"):
            self.assertEqual(names[name], "2.9.0")
        self.assertEqual(names["numpy"], "1.26.4")
        self.assertEqual(names["onnxruntime"], "1.22.1")
        for name in ("x-0.1-cp310-cp310-manylinux_2_28_aarch64.whl",
                     "x-0.1-cp311-cp311-manylinux_2_28_x86_64.whl",
                     "x-0.1-cp312-abi3-manylinux_2_28_aarch64.whl",
                     "x-0.1-cp311-cp311-manylinux_2_40_aarch64.whl"):
            self.assertRaises(ValueError, package.wheel, name)

    def test_cache_is_allowlisted_and_export_is_atomic(self):
        cache = self.folder / "cache"
        cache.mkdir()
        name = "sample-1.0-py3-none-any.whl"
        data = b"synthetic wheel bytes, never installed"
        pins = {name: sha256(data).hexdigest()}
        with patch.object(package, "dependencies", return_value=pins), \
                patch("urllib.request.urlopen", side_effect=AssertionError):
            self.assertRaises(ValueError, package.build, self.out, [cache])
            self.assertFalse(self.out.exists())
            (cache / name).write_bytes(b"wrong")
            self.assertRaises(ValueError, package.build, self.out, [cache])
            self.assertFalse(self.out.exists())
            (cache / name).write_bytes(data)
            (cache / "not_requested.whl").write_bytes(b"unlisted")
            identity = package.build(self.out, [cache])
        self.assertEqual(list((self.out / "wheels").iterdir()), [self.out / "wheels" / name])
        self.assertEqual(verify(self.out, wheels=True), identity)
        # Simulate only command construction. Do not contact a Docker daemon.
        fake = """
        uname() { if [[ $1 == -m ]]; then echo aarch64; else echo Linux; fi; }
        docker() {
            [[ "$1" == build && "$2" == --network=none && "$3" == --platform &&
               "$4" == linux/arm64 && "$5" == --tag && "$6" == "ascendvox-cv2:$release" &&
               "$7" == --iidfile && "$9" == "$base" ]] || exit 3
            printf 'sha256:%064d' 0 > "$8"
        }
        source "$0" build
        """
        result = subprocess.run(["bash", "-c", fake, self.out / "deploy.sh"], text=True,
                                capture_output=True, check=True, timeout=15)
        self.assertEqual(result.stdout.strip(), "sha256:" + "0" * 64)
        (self.out / "wheels" / name).unlink()
        self.assertRaises(ValueError, verify, self.out)


if __name__ == "__main__":
    unittest.main()
