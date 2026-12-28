"""Release jobs do not read another model's sources during planning or stop on a failed sibling."""
from contextlib import redirect_stderr
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import sdk_jobs


class IndependentChecks(unittest.TestCase):
    def test_plan_does_not_open_a_descriptor(self):
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("read a file")):
            small = list(sdk_jobs.jobs("zzz,aaa,bbb"))
            every = list(sdk_jobs.jobs("bbb,zzz,aaa", exhaustive=True))
        self.assertEqual([j["value"] for j in small],
                         ["core", "aaa", "bbb", "zzz", "aaa", "bbb", "zzz", "aaa,bbb,zzz"])
        self.assertEqual([j["value"] for j in every if j["option"] == "models"],
                         ["aaa", "bbb", "zzz", "aaa,bbb", "aaa,zzz", "bbb,zzz", "aaa,bbb,zzz"])
        self.assertEqual(len(list(sdk_jobs.jobs("one"))), 3)
        for selected in ("", "../", "x,x", "a,,b", "core", "inspect", "x,--abc"):
            with self.assertRaises(ValueError):
                list(sdk_jobs.jobs(selected))

    def test_failed_sibling_retains_neither_payload_nor_success_status(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output"
            def attempt(job, candidate, previous):
                self.assertEqual(previous, Path("baseline"))
                (candidate / "payload").write_text(job["value"])
                if "broken" in job["value"]:
                    raise subprocess.CalledProcessError(1, "simulated")
            with mock.patch.object(sdk_jobs, "execute", side_effect=attempt), redirect_stderr(io.StringIO()):
                rows = sdk_jobs.run(list(sdk_jobs.jobs("broken,ready")), out, previous=Path("baseline"))
            self.assertEqual(rows, json.loads((out / "summary.json").read_bytes()))
            self.assertEqual([j["passed"] for j in rows], [True, False, True, False, True, False])
            self.assertEqual(sorted(p.read_text() for p in out.rglob("payload")), ["core", "ready", "ready"])
            for row in rows:
                self.assertEqual(row["passed"], "directory" in row)
            with self.assertRaises(FileExistsError):
                sdk_jobs.run([], out)

    def test_every_copied_archive_is_bound_to_its_job(self):
        with tempfile.TemporaryDirectory() as folder:
            dist = Path(folder)
            group = dist / "bundle"
            group.mkdir()
            job = dict(option="models", value="whisper")
            names = ["demo-1.0.tar.gz", "demo-1.0-py3-none-any.whl"]
            for name in names:
                (group / name).write_bytes(b"ok")
            record = json.dumps({"bundle": {n: {"bytes": 2, "sha256": sha256(b"ok").hexdigest()}
                                             for n in names}})
            with mock.patch.object(sdk_jobs, "verify", return_value=json.loads(record)["bundle"]) as read:
                self.assertEqual(sdk_jobs.receipt(job, dist, record), json.loads(record))
                read.assert_called_once_with(group, {"models": "whisper"})
            # Matching names, lengths and hashes in a self-reported pair do not
            # prove that the pair belongs to the requested model.
            with self.assertRaisesRegex(ValueError, "selected release"):
                sdk_jobs.receipt(job, dist, record)
            with mock.patch.object(sdk_jobs, "verify", return_value={}):
                with self.assertRaisesRegex(ValueError, "archive contents differ"):
                    sdk_jobs.receipt(job, dist, record)
            with self.assertRaises(ValueError):
                sdk_jobs.receipt(dict(option="component", value="core"), dist, record)
            (group / names[0]).write_bytes(b"no")
            with self.assertRaisesRegex(ValueError, "copy differs"):
                sdk_jobs.receipt(job, dist, record)
            (group / names[0]).write_bytes(b"ok")
            (group / "extra").touch()
            with self.assertRaisesRegex(ValueError, "incorrect release contents"):
                sdk_jobs.receipt(job, dist, record)

    def test_expected_groups_come_from_the_selected_inputs(self):
        for name, expected in (
            ("core", []),
            ("fastconformer", ["library-fastconformer"]),
            ("whisper", ["provider-whisper"]),
            ("canary", ["library-fastconformer", "provider-canary"]),
            ("parakeet", ["library-fastconformer", "library-transducer", "provider-parakeet"]),
        ):
            with self.subTest(component=name):
                result = sdk_jobs.groups(dict(option="component", value=name))
                self.assertEqual(set(result), {"core", *expected})
                for key, settings in result.items():
                    self.assertEqual(settings, {"component": key.split("-")[-1]})
        self.assertEqual(sdk_jobs.groups(dict(option="models", value="nemotron,canary")),
                         {"bundle": {"models": "nemotron,canary"}})

    def test_verify_never_follows_a_linked_report_or_release(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dist = folder / "dist"
            dist.mkdir()
            report = folder / "report.json"
            report.symlink_to(dist / "untrusted")
            job = dict(option="component", value="core")
            with self.assertRaisesRegex(ValueError, "job directory"):
                sdk_jobs.verify_job(job, folder)
            report.unlink()
            report.write_text('{"core": {}}')
            dist.rmdir()
            dist.symlink_to(folder)
            with self.assertRaisesRegex(ValueError, "missing verified"):
                sdk_jobs.verify_job(job, folder)
            (folder / "extra").touch()
            with self.assertRaisesRegex(ValueError, "job directory"):
                sdk_jobs.verify_job(job, folder)

    def test_no_receipt_is_a_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"{}")):
                with self.assertRaises(ValueError):
                    sdk_jobs.execute(dict(option="component", value="core"), Path(folder))


if __name__ == "__main__":
    unittest.main()
