"""Exercise the source-only build boundary with synthetic files, without runtime inputs."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from stage_runtime import ROOT, digest, read, read_tar, safe_name, stage


def archive(*members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as out:
        for name, kind in members:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            out.addfile(entry)
    return buffer.getvalue()


class Staging(unittest.TestCase):
    def test_reject_invalid_names(self):
        for name in ("", "/rooted", "../other", "a/../b", "a//b", r"a\b", "C:/temp", "a/./b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_name(name)

    def test_archive_requires_unique_regular_files(self):
        ok = ("nested/module.py", tarfile.REGTYPE)
        self.assertEqual(read_tar(archive(ok), 1), {ok[0]: b""})
        for entries in ((ok, ok), (("link", tarfile.SYMTYPE),), (("../up", tarfile.REGTYPE),)):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                read_tar(archive(*entries), len(entries))
        with self.assertRaises(ValueError):
            read_tar(archive(ok), 2)

    def test_input_pin_and_failed_stage_leave_no_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            src = root / "external"
            src.mkdir()
            (src / "example").write_bytes(b"fixture")
            self.assertEqual(read(src, "example", digest(b"fixture")), b"fixture")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                read(src, "example", digest(b"other"))
            out = root / "result"
            with self.assertRaisesRegex(ValueError, "missing or linked"):
                stage(src, out)
            self.assertFalse(out.exists())

    def test_do_not_stage_into_source_trees_or_existing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder).resolve()
            for path in (ROOT, ROOT / "build", src, src / "build"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    stage(src, path)


if __name__ == "__main__":
    unittest.main()
