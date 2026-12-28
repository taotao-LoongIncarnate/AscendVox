"""Exercise both offline archive selections and the generated restart command in a new home."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deployment.cosyvoice2 import installer
from deployment.cosyvoice2.verify import ARCHIVE


def fixture(path, root, rel, data):
    checksum = f"{sha256(data).hexdigest()}  {rel}\n".encode()
    with tarfile.open(path, "w") as tar:
        for item, raw in ((rel, data), ("SHA256SUMS", checksum)):
            info = tarfile.TarInfo(root + "/" + item)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        if root == "AscendVox-CosyVoice2":
            info = tarfile.TarInfo(root + "/image")
            info.type = tarfile.DIRTYPE
            info.mode = 0o700
            tar.addfile(info)


class Install(unittest.TestCase):
    def test_customer_offline_and_custom_model(self):
        with tempfile.TemporaryDirectory(prefix="cv2 test ") as directory:
            base = Path(directory).resolve()
            kit = base / "AscendVox-CosyVoice2-2026.12.27.tar"
            model = base / "CosyVoice2-0.5B-eec1ae6.tar"
            image = base / ARCHIVE
            image.write_bytes(b"offline image")
            fixture(kit, "AscendVox-CosyVoice2", "start.sh",
                    b"""python3 -IBS -c 'import sys,json;print(json.dumps(sys.argv[1:]))' "$@"\n""")
            fixture(model, "CosyVoice2-0.5B", "model/test", b"example")
            setup = base / "install.sh"
            installer.build(kit, model, image, setup)
            target = base / "customer's kit"

            def call(*args, script=setup, expect=0):
                p = subprocess.run(["bash", script, *args], cwd=base.parent, capture_output=True, timeout=15)
                self.assertEqual(p.returncode, expect, p.stderr)
                if not expect:
                    return json.loads(p.stdout.splitlines()[-1])

            audio = "customer's reference.wav"
            result = call("--into", target, "--backend", "docker", "--reference", audio)
            self.assertIn(str(target / "CosyVoice2-0.5B/model"), result)
            self.assertEqual(result[-1], audio)
            self.assertEqual((target / "AscendVox-CosyVoice2/image" / ARCHIVE).read_bytes(), image.read_bytes())
            self.assertEqual(call("--client", "--help", script=target / "launch.sh"), ["--client", "--help"])
            again = call("--reference", audio, script=target / "launch.sh")
            self.assertEqual(again[:2], ["--backend", "docker"])
            call("--into", target, expect=2)
            image.unlink()
            native = base / "install-native.sh"
            subprocess.run([sys.executable, "-IBS", installer.__file__, "--native-only",
                            "--kit", kit, "--model", model, "--output", native],
                           stdout=subprocess.PIPE, check=True, timeout=15)
            plain = base / "native"
            call("--into", plain, "--backend", "docker", "--image", "any", script=native, expect=2)
            result = call("--into", plain, "--reference", audio, script=native)
            self.assertEqual(result, ["--backend", "native", "--model",
                                      str(plain / "CosyVoice2-0.5B/model"), "--reference", audio])
            model.unlink()
            custom = base / "custom"
            result = call("--into", custom, "--model", "/srv/custom", "--reference", audio)
            self.assertEqual(result, ["--backend", "native", "--model", "/srv/custom", "--reference", audio])
            kit.write_bytes(b"wrong version")
            call("--into", base / "bad", "--download", expect=2)
            self.assertFalse((base / "bad").exists())


if __name__ == "__main__":
    unittest.main()
