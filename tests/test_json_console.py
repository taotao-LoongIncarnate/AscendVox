"""Exercise the real task parser, stdout descriptor and shutdown path without weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True) / "app"
    del sys.argv[i:i + 2]

# Only replace the expensive synthesis step. Do not filter or split stdout.
ENGINE = r"""
import atexit, ctypes, os, runpy, subprocess, sys
import ascendvox as av

def noisy(*args, **kwargs):
    print("python progress")
    os.write(1, b".")
    ctypes.CDLL(None).printf(b"buffered diagnostic")
    subprocess.check_call([sys.executable, "-ISc", "print('child progress')"])
    atexit.register(os.write, 1, b"late diagnostic")
    if kwargs.get("voice") == "fail":
        raise RuntimeError("engine failed")
    return av.Speech(b"\x10\x00" * 240, 24000,
                     av.Execution("cosyvoice2", "test", "cpu", "fp32", "eager", "single", "none"))

av.synthesize = noisy
if sys.argv.pop(1) == "module":
    runpy.run_module("ascendvox", run_name="__main__")
else:
    from ascendvox.cli import console
    raise SystemExit(console())
"""


class JsonConsole(unittest.TestCase):
    def child(self, script, *args, cwd=None):
        init = ""
        if (ROOT / "ascendvox/__init__.py").is_file():
            init = f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        return subprocess.run([sys.executable, "-IBc", init + script, *args],
                              cwd=cwd, capture_output=True, timeout=30)

    def test_native_output_through_process_exit_never_reaches_json(self):
        for entry in ("module", "console"):
            for voice in ("ok", "fail"):
                with self.subTest(entry=entry, voice=voice), tempfile.TemporaryDirectory() as tmp:
                    child = self.child(ENGINE, entry, "synthesize", "weights", "--voice", voice,
                                       "--text", "Hello", "--output", "听.wav", cwd=tmp)
                    for msg in (b"python progress", b".", b"buffered diagnostic", b"child progress", b"late diagnostic"):
                        self.assertIn(msg, child.stderr)
                    path = Path(tmp) / "听.wav"
                    if voice == "fail":
                        self.assertEqual(child.returncode, 2)
                        self.assertEqual(child.stdout, b"")
                        self.assertIn(b"engine failed", child.stderr)
                        self.assertFalse(path.exists())
                    else:
                        self.assertEqual(child.returncode, 0, child.stderr)
                        report = json.loads(child.stdout.decode("utf-8"))
                        self.assertEqual(report["output"], path.name)
                        with wave.open(str(path)) as wav:
                            self.assertEqual((wav.getframerate(), wav.getnframes()), (24000, 240))
                            self.assertEqual(report["frames"], wav.getnframes())

    def test_in_process_and_help_keep_stdout(self):
        child = self.child("from ascendvox.cli import main\nmain(['models'])\nprint('caller')")
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertTrue(child.stdout.endswith(b"\ncaller\n"))
        child = self.child(ENGINE, "module", "synthesize", "--help")
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn(b"--prompt-wav", child.stdout)
        self.assertEqual(child.stderr, b"")


if __name__ == "__main__":
    unittest.main()
