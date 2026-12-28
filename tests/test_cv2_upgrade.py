"""Round-trip independent client updates with moved and changed release files."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deployment.cosyvoice2 import upgrade


def make(folder, name, rows):
    path = folder / name
    with tarfile.open(path, "w:") as archive:
        for key, data in rows:
            member = tarfile.TarInfo(key)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))
    return path


class Update(unittest.TestCase):
    def test_two_release_paths_rename_and_reorder_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            weights = bytes(range(256)) * 2048
            python = b"host" * 65536
            base = make(root, "native.tar", [("model", weights), ("runtime", python)])
            image = make(root, "docker.tar", [("blob", python)])
            latest = make(root, "new.tar", [("start", b"1"), ("host", python), ("w", weights), ("end", b"2")])
            layer = make(root, "image.tar", [("info", b"new"), ("base", python)])
            patch = root / "update.pyz"
            pairs = [(base, latest), (image, layer)]
            expected = upgrade.build(pairs, patch)
            self.assertLess(patch.stat().st_size, 20000)
            self.assertEqual(expected, upgrade.build(pairs, root / "again.pyz"))
            for old, new in pairs:
                out = root / ("rebuilt-" + new.name)
                command = [sys.executable, "-IBS", str(patch), str(old)]
                checked = subprocess.check_output([*command, "--check"], text=True)
                self.assertIn(sha256(new.read_bytes()).hexdigest(), checked)
                subprocess.run([*command, "--output", str(out)], check=True, stdout=subprocess.PIPE)
                self.assertEqual(new.read_bytes(), out.read_bytes())
                with self.assertRaisesRegex(ValueError, "unused output"):
                    upgrade.apply(patch, old, new)

    def test_unrelated_or_damaged_download_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            same = ("large", bytes(10000))
            source = make(root, "base.tar", [same, ("config", b"A")])
            target = make(root, "next.tar", [same, ("config", b"B")])
            patch, out = root / "patch.pyz", root / "out.tar"
            upgrade.build([(source, target)], patch)
            with self.assertRaisesRegex(ValueError, "unrecognised source"):
                upgrade.apply(patch, target, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
