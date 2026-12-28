"""Standard-library, offline tests for the pinned CosyVoice 2 downloader."""
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = (Path(sys.argv[i+1]) / "app").resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT))
from models.cosyvoice2.inventory import Asset, Inventory
from tools import cv2_fetch as fetch


def spec(data):
    return len(data), hashlib.sha256(data).hexdigest()


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = Message()
        for k, v in headers.items():
            self.headers[k.replace("_", "-")] = str(v)


class Snapshot(unittest.TestCase):
    def test_official_inventory(self):
        self.assertEqual(len(fetch.FILES), 13)
        self.assertNotIn("CosyVoice-BlankEN/model.safetensors", fetch.FILES)
        files = tuple(Asset(name, (length,), pin) for name, (length, pin) in fetch.FILES.items())
        inv = Inventory(Path("/nonexistent"), files, 25, None)
        self.assertEqual(sum(asset.size for asset in files), 3085857547)
        self.assertEqual(inv.model_id, fetch.MODEL_ID)
        self.assertTrue(inv.summary()["reference_match"].endswith("@" + fetch.REVISION))
        self.assertEqual(fetch.FILES["config.json"], spec(b"{}"))
        for key in ("huggingface", "modelscope"):
            self.assertRegex(fetch.SOURCES[key], r"/resolve/[0-9a-f]{40}/$")

    def test_redirect_hosts_and_headers(self):
        handler = fetch.Redirects()
        req = Request(fetch.SOURCES["huggingface"] + "llm.pt", headers={
            "Range": "bytes=5-", "Authorization": "dummy", "Cookie": "bogus", "Proxy-Authorization": "test"})
        for host in ("huggingface.co", "us.aws.cdn.hf.co", "cdn-lfs-cn-1.modelscope.cn"):
            new = handler.redirect_request(req, None, 302, "", {}, f"https://{host}/file")
            self.assertEqual(dict(new.header_items()), {"Range": "bytes=5-"})
        for url in ("http://huggingface.co/", "file:///tmp/path", "https://127.0.0.1/",
                    "https://bad.invalid@huggingface.co/", "https://huggingface.co:8443/",
                    "https://not-hf.co/", "https://cdn.hf.co.invalid/"):
            with self.subTest(url=url), self.assertRaises(fetch.Failure):
                handler.redirect_request(req, None, 302, "", {}, url)

    def test_reject_bad_range_or_framing(self):
        duplicate = Response(b"", 200, Content_Length=9)
        duplicate.headers["Content-Length"] = "9"
        for response in (
            duplicate,
            Response(b"", 206),
            Response(b"", 206, Content_Range="bytes 1-8/9"),
            Response(b"", 206, Content_Range="bytes 2-7/9"),
            Response(b"", 206, Content_Range="bytes 2-8/99"),
            Response(b"", 200, Content_Length=8),
            Response(b"", 200, Content_Range="bytes 2-8/9"),
            Response(b"", 200, Content_Length=9, Transfer_Encoding="chunked"),
            Response(b"", 200, Content_Encoding="gzip"), Response(b"", 304),
        ):
            with self.assertRaises(fetch.Retry):
                fetch._range(response, 2, 9)
        self.assertEqual(fetch._range(Response(b"", 206, Content_Range="bytes 2-8/9"), 2, 9), 2)
        self.assertEqual(fetch._range(Response(b"", 200, Content_Length=9), 2, 9), 0)


class Local(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name) / "model"
        self.stage = self.output.with_name(".model.cv2-download")
        self.name = "llm.pt"
        self.data = b"verified checkpoint bytes"
        self.enterContext(patch.object(fetch, "FILES", {self.name: spec(self.data)}))
        self.build = self.enterContext(patch.object(fetch, "build_opener"))
        self.open = self.build.return_value.open
        self.pause = self.enterContext(patch.object(fetch.time, "sleep"))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def fetch(self, retries=0, source="huggingface"):
        return fetch.run(self.output, fetch=True, retries=retries, source=source, timeout=8)

    def start_partial(self):
        self.open.return_value = Response(self.data[:5])
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertFalse(self.output.exists())
        return next(self.stage.iterdir()) / self.name

    def success(self):
        self.open.return_value = Response(self.data, Content_Length=len(self.data))
        self.assertEqual(self.fetch()["action"], "published")
        self.assertFalse(self.stage.exists())
        self.assertEqual((self.output / self.name).read_bytes(), self.data)

    def test_publish_permissions_and_offline_recheck(self):
        self.success()
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.output / self.name).stat().st_mode), 0o600)
        self.build.reset_mock()
        self.assertEqual(fetch.run(self.output)["action"], "verified")
        self.assertEqual(self.fetch()["action"], "verified")
        self.build.assert_not_called()

    def test_verify_missing_model_has_no_side_effects(self):
        with self.assertRaises(FileNotFoundError):
            fetch.run(self.output)
        self.assertEqual(list(self.output.parent.iterdir()), [])
        self.build.assert_not_called()

    def test_extra_readme_must_be_pinned_and_unlinked(self):
        self.success()
        readme = self.output / "README.md"
        readme.write_bytes(b"official")
        with patch.object(fetch, "README", spec(b"official")):
            self.assertEqual(fetch.run(self.output)["files"], 1)
            linked = self.output.parent / "other"
            os.link(readme, linked)
            with self.assertRaises(fetch.Failure):
                fetch.run(self.output)
            linked.unlink()
            readme.write_bytes(b"tampered")
            with self.assertRaisesRegex(fetch.Failure, "README"):
                self.fetch()
            self.assertEqual(readme.read_bytes(), b"tampered")
        self.assertEqual(self.open.call_count, 1)

    def test_interrupted_fetch_returns_130_then_resumes(self):
        self.open.side_effect = KeyboardInterrupt()
        with self.assertRaises(SystemExit) as exc:
            fetch.main(["fetch", "--model-dir", str(self.output)])
        self.assertEqual(exc.exception.code, 130)
        self.assertFalse(self.output.exists())
        self.assertTrue(self.stage.is_dir())
        self.open.side_effect = None
        self.success()

    def test_recover_full_size_corrupt_staging_file(self):
        part = self.start_partial()
        part.write_bytes(b"?" * len(self.data))
        self.success()
        self.assertIsNone(self.open.call_args.args[0].get_header("Range"))

    def test_resume_after_short_body(self):
        part = self.start_partial()
        self.assertEqual(part.read_bytes(), self.data[:5])
        n = len(self.data)
        self.open.return_value = Response(self.data[5:], 206, Content_Range=f"bytes 5-{n-1}/{n}", Content_Length=n-5)
        self.fetch()
        self.assertEqual(self.open.call_args.args[0].get_header("Range"), "bytes=5-")
        self.assertEqual((self.output / self.name).read_bytes(), self.data)

    def test_resume_after_bad_range_or_ignored_range(self):
        part = self.start_partial()
        self.open.return_value = Response(self.data, 206, Content_Range=f"bytes 0-{len(self.data)-1}/{len(self.data)}")
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual(part.read_bytes(), self.data[:5])
        self.success()

    def test_corruption_never_published(self):
        self.open.side_effect = [Response(b"?" * len(self.data)), Response(self.data + b"!")]
        with self.assertRaises(fetch.Failure):
            self.fetch(retries=1)
        self.assertFalse(self.output.exists())
        self.pause.assert_called_once()
        self.open.side_effect = None
        self.success()

    def test_http_retry_and_private_errors(self):
        private = "redacted-test-value"
        error = HTTPError("https://example.invalid/?" + private, 503, private, {}, io.BytesIO())
        self.open.side_effect = [error, OSError(private), Response(self.data)]
        self.fetch(retries=2)
        self.assertEqual(self.open.call_count, 3)
        self.assertEqual(self.pause.call_count, 2)
        self.assertNotIn(private, self.errors.getvalue())
        self.assertIn("503", self.errors.getvalue())

    def test_mirror_integrity_and_empty_config(self):
        files = {"config.json": spec(b"{}"), self.name: spec(self.data)}
        with patch.object(fetch, "FILES", files):
            self.open.side_effect = [OSError(), Response(self.data)]
            self.fetch(source="auto")
            self.assertEqual((self.output / "config.json").read_bytes(), b"{}")
            urls = [call.args[0].full_url for call in self.open.call_args_list]
            self.assertEqual(urls, [fetch.SOURCES["huggingface"] + "config.json",
                                    fetch.SOURCES["modelscope"] + self.name])

    def test_skip_completed_partial_files(self):
        files = {self.name: spec(self.data), "CosyVoice-BlankEN/config.json": spec(b"done")}
        with patch.object(fetch, "FILES", files):
            self.open.side_effect = [Response(b"done"), TimeoutError(), Response(self.data)]
            with self.assertRaises(fetch.Failure):
                self.fetch()
            self.fetch()
            self.assertEqual(self.open.call_count, 3)
            self.assertEqual(self.open.call_args.args[0].full_url, fetch.SOURCES["huggingface"] + self.name)

    def test_bad_destination_is_untouched(self):
        self.output.mkdir()
        marker = self.output / "keep"
        marker.write_bytes(b"existing")
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual(marker.read_bytes(), b"existing")
        self.assertFalse(self.stage.exists())
        self.build.assert_not_called()

    def test_no_overwrite_after_publication(self):
        self.success()
        asset = self.output / self.name
        asset.write_bytes(b"!" * len(self.data))
        for active in (False, True):
            with self.assertRaises(fetch.Failure):
                fetch.run(self.output, fetch=active)
        self.assertEqual(asset.read_bytes(), b"!" * len(self.data))
        self.assertEqual(self.open.call_count, 1)

    def test_publication_race(self):
        def race(*_, **__):
            self.output.mkdir()
            (self.output / "keep").write_bytes(b"owner")
            return Response(self.data)
        self.open.side_effect = race
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual((self.output / "keep").read_bytes(), b"owner")
        self.assertFalse((self.output / self.name).exists())

    def test_no_replacement_even_after_existence_check(self):
        install = fetch._install
        def race(work, payload, parent, name):
            self.output.mkdir()
            install(work, payload, parent, name)
        with patch.object(fetch, "_install", side_effect=race):
            self.open.return_value = Response(self.data)
            with self.assertRaisesRegex(fetch.Failure, "without replacement"):
                self.fetch()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_reject_parent_traversal_and_source_tree(self):
        with patch.object(fetch, "_publish") as publish:
            for dest in (self.output.parent / ".." / "other", ROOT / ".unpublished-test-model"):
                with self.assertRaises(fetch.Failure):
                    fetch.run(dest, fetch=True)
            publish.assert_not_called()

    def test_refuse_busy_or_foreign_stage(self):
        part = self.start_partial()
        with fetch._directory(self.stage) as directory:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(fetch.Failure, "another fetch"):
                self.fetch()
        marker = self.stage / "extra"
        marker.write_bytes(b"keep")
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual(marker.read_bytes(), b"keep")
        self.assertEqual(part.read_bytes(), self.data[:5])

    def test_refuse_parent_destination_or_stage_link(self):
        another = Path(self.tmp.name) / "elsewhere"
        another.mkdir()
        for link in (self.output, self.stage):
            link.symlink_to(another, target_is_directory=True)
            with self.assertRaises((fetch.Failure, OSError)):
                self.fetch()
            if link == self.output:
                with self.assertRaises((fetch.Failure, OSError)):
                    fetch.run(link / "nested", fetch=True)
            link.unlink()
        self.assertFalse(list(another.iterdir()))
        self.build.assert_not_called()

    def test_partial_link_and_mode_change(self):
        external = Path(self.tmp.name) / "keep"
        external.write_bytes(b"existing")
        part = self.start_partial()
        part.unlink()
        part.symlink_to(external)
        with self.assertRaises((fetch.Failure, OSError)):
            self.fetch()
        part.unlink()
        os.link(external, part)
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual(external.read_bytes(), b"existing")
        part.unlink()
        part.write_bytes(b"a")
        part.chmod(0o644)
        with self.assertRaises(fetch.Failure):
            self.fetch()
        self.assertEqual(part.read_bytes(), b"a")

    def test_verify_no_wrong_files_or_links(self):
        self.success()
        unexpected = self.output / "other"
        unexpected.touch()
        with self.assertRaises(fetch.Failure):
            fetch.run(self.output)
        unexpected.unlink()
        sub = self.output / fetch.BLANK
        sub.rmdir()
        sub.symlink_to(self.output, target_is_directory=True)
        with self.assertRaises(OSError):
            fetch.run(self.output)

    def test_insufficient_space(self):
        with patch.object(fetch, "_available", return_value=len(self.data) + fetch.RESERVE - 1):
            with self.assertRaisesRegex(fetch.Failure, "free bytes"):
                self.fetch()
            self.build.assert_not_called()
        self.success()

    def test_cli_no_argument_or_url_leak(self):
        private = "signed-value-placeholder"
        self.open.side_effect = OSError(private)
        for args, expected in ((["--source", "https://example.invalid/?" + private], 2), ([], 1)):
            with self.assertRaises(SystemExit) as exc:
                fetch.main(["fetch", "--model-dir", str(self.output), *args])
            self.assertEqual(exc.exception.code, expected)
            self.assertNotIn(private, self.errors.getvalue())

    def test_cli_reject_invalid_options_before_network(self):
        for args in (["--retries", "6"], ["--timeout", "0"], ["--timeout", "601"]):
            with self.assertRaises(SystemExit) as exc:
                fetch.main(["fetch", "--model-dir", str(self.output), *args])
            self.assertEqual(exc.exception.code, 2)
        self.build.assert_not_called()
        self.assertFalse(self.stage.exists())

    def test_cli_offline(self):
        self.success()
        with redirect_stdout(io.StringIO()) as stdout:
            fetch.main(["verify", "--model-dir", str(self.output)])
        self.assertEqual(json.loads(stdout.getvalue())["bytes"], len(self.data))
        self.assertEqual(self.open.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
