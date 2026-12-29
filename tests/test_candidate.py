"""Admission checks for public examples, worker placement and matched Canary windows."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples import checkpoint, first_run
from tools import accept_installed as accept
from tools import cpu_placement as placement
from tools.ci_matrix import jobs
from tools.compare_canary import ORDER, reduce_results


class Fixtures(unittest.TestCase):
    def test_first_run_consent_and_candidate_pairing_precede_side_effects(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            args = Namespace(accept_model_terms=False, release=None, ledger=None, work=Path(tmp) / "run")
            with self.assertRaisesRegex(ValueError, "terms"):
                first_run.run(args)
            args.accept_model_terms = True
            args.release = Path(tmp)
            with self.assertRaisesRegex(ValueError, "ledger"):
                first_run.run(args)
            self.assertFalse(args.work.exists())
            run.assert_not_called()

    def test_model_sources_match_native_pins(self):
        from tools import cv2_fetch
        cv = checkpoint.INDEX["cosyvoice2"]
        self.assertEqual(cv["revision"], cv2_fetch.REVISION)
        self.assertEqual({name: (item["bytes"], item["sha256"]) for name, item in cv["files"].items()},
                         cv2_fetch.FILES)
        refs = json.loads((ROOT / "models/whisper/public_checkpoints.json").read_bytes())
        whisper = checkpoint.INDEX["whisper"]
        ref, = [v[whisper["repo"]] for v in refs.values() if isinstance(v, dict) and whisper["repo"] in v]
        self.assertEqual({k: whisper[k] for k in ref}, ref)
        for spec in checkpoint.INDEX.values():
            self.assertTrue(spec["license"])
            self.assertTrue(checkpoint.names(spec))

    def test_checkpoint_resume_and_tamper(self):
        body = b"official-bytes"
        spec = dict(repo="example/test", revision="a"*40,
                    files={"model.nemo": dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "test"
            partial = root / ".test.partial"
            partial.mkdir()
            (partial / "model.nemo").write_bytes(body[:3])
            with patch.object(checkpoint, "build_opener") as opener:
                src = io.BytesIO(body[3:])
                src.status = 206
                src.headers = {"Content-Range": f"bytes 3-{len(body)-1}/{len(body)}"}
                opener.return_value.open.return_value = src
                path = checkpoint.obtain(spec, folder, download=True)
                self.assertEqual(opener.return_value.open.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(checkpoint.obtain(spec, folder), path)
            path.write_bytes(body.upper())
            with self.assertRaisesRegex(ValueError, "SHA256"):
                checkpoint.obtain(spec, folder, download=True)
            path.unlink()
            path.symlink_to(root / "foreign")
            with self.assertRaisesRegex(ValueError, "link"):
                checkpoint.obtain(spec, folder)
            with self.assertRaisesRegex(ValueError, "invalid"):
                checkpoint.names(dict(spec, files={"../bad": spec["files"]["model.nemo"]}))

    def test_ledger_and_unfiltered_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / "compatibility.json"
            catalog.write_text('{"schema": 1}')
            sums = root / "SHA256SUMS"
            sums.write_text(accept.digest(catalog) + "  compatibility.json\n")
            pin = accept.digest(sums)
            self.assertEqual(accept.read_catalog(root, pin)[0]["schema"], 1)
            catalog.write_text('{"schema": 2}')
            with self.assertRaisesRegex(ValueError, "catalog"):
                accept.read_catalog(root, pin)
            with self.assertRaisesRegex(ValueError, "ledger"):
                accept.read_catalog(root, "0" * 64)
            with patch("subprocess.run") as run, patch.object(sys, "executable", str(root / "python")):
                (root / "ascendvox").touch()
                for bad in (b'.{"frames":2}', b'{}.', b'{}\n{}'):
                    run.return_value.stdout = bad
                    with self.assertRaises(json.JSONDecodeError):
                        accept.json_cli(root, "synthesize")

    def test_isolated_worker_restores_only_absolute_cann_imports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            root = Path(tmp).resolve()
            home = root / "toolkit"
            package = home / "python/site-packages"
            tbe = home / "opp/built-in/op_impl/ai_core/tbe"
            for folder, name in ((tbe, "compiler_test_only"), (package, "op_test_only")):
                folder.mkdir(parents=True)
                (folder / (name + ".py")).write_text("ok = True")
            os.environ.update(ASCEND_HOME_PATH=str(home), PYTHONPATH=str(root) + os.pathsep)
            script = root / "test.py"
            script.write_text(
                "import sys,compiler_test_only,op_test_only\n"
                "assert sys.flags.isolated and sys.flags.no_user_site and not set(sys.path) & {'', " +
                repr(str(root)) + "}\n"
                "assert sys.argv[1:] == ['--worker']\n")
            accept.prepare_python("npu:0")
            subprocess.run([*accept.worker_command(sys.executable, script, "npu:0"), "--worker"],
                           cwd=root, check=True)
            accept.prepare_python("cpu")
            self.assertNotIn("PYTHONPATH", os.environ)
            tbe.rename(root / "outside")
            tbe.symlink_to(root / "outside")
            with self.assertRaisesRegex(ValueError, "CANN"):
                accept.prepare_python("npu:0")

    def test_generated_kit_links_cover_both_layouts(self):
        from deployment.cosyvoice2 import guides
        for name, links in guides.LINKS.items():
            output = guides.render(name).decode()
            for original, deployed in links.items():
                self.assertTrue((guides.HERE / original).is_file())
                self.assertIn("](" + deployed, output)
                self.assertNotIn("](" + original + ")", output)
        self.assertIn("](client/README.md#check-readings-before-synthesis)",
                      guides.render("OPERATIONS.md").decode())

    def test_kit_download_is_scoped_and_never_fetches_a_bad_origin(self):
        from tools import kit_python, get_release
        with tempfile.TemporaryDirectory() as tmp, patch.object(kit_python, "download_asset") as download:
            with patch("builtins.print"):
                kit_python.fetch(Path(tmp), offline=True)
            self.assertEqual(download.call_count, 2)
            for call in download.call_args_list:
                origin, ref, row, folder = call.args
                self.assertEqual((origin, ref), (get_release.PYTHON_BASE, kit_python.host_python.BUILD))
                self.assertEqual(row["sha256"], kit_python.host_python.PINS[row["name"]])
                self.assertTrue(call.kwargs["offline"])
                with self.assertRaisesRegex(ValueError, "origin"):
                    get_release.download_asset("http://example.org", ref, row, folder)
                with self.assertRaisesRegex(ValueError, "tag"):
                    get_release.download_asset(origin, "../bad", row, folder)

    def test_ci_selection_never_requires_a_sibling(self):
        self.assertEqual(jobs("canary")["models"], ["canary"])
        self.assertEqual(jobs("transducer")["shared"], ["transducer"])
        self.assertEqual(jobs("core")["models"], [])
        with self.assertRaises(ValueError):
            jobs("other\nmodels=bad")


class Scheduling(unittest.TestCase):
    def test_single_node_intersection_respects_smt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, ids in enumerate(("0-3", "4-7")):
                node = root / f"node/node{i}"
                node.mkdir(parents=True)
                (node / "cpulist").write_text(ids)
            for cpu in range(8):
                topology = root / f"cpu/cpu{cpu}/topology"
                topology.mkdir(parents=True)
                first = cpu - cpu % 2
                (topology / "thread_siblings_list").write_text(f"{first}-{first+1}")
            allowed = {0, 1, 5, 6, 7}
            self.assertEqual(placement.plan(2, allowed=allowed, system=root),
                             dict(node=1, cpus=[5, 6], allowed_count=5))
            with self.assertRaisesRegex(ValueError, "no allowed"):
                placement.plan(2, node=0, allowed=allowed, system=root)
            with self.assertRaisesRegex(ValueError, "no allowed"):
                placement.plan(3, allowed=allowed, system=root)
        with self.assertRaises(ValueError):
            placement.cpus("5-2")
        with patch("os.sched_getaffinity", return_value={1}), patch("os.sched_setaffinity") as setter:
            with self.assertRaisesRegex(ValueError, "unavailable"):
                placement.pin([0, 1])
            setter.assert_not_called()

    def test_pre_exec_preserves_output_and_parent(self):
        before = os.sched_getaffinity(0)
        if not Path("/sys/devices/system/node/node0/cpulist").exists():
            self.skipTest("Linux NUMA topology not exposed")
        output = subprocess.check_output([sys.executable, "-IBS", ROOT / "tools/cpu_placement.py",
                                          "--cores", "1", "--threads", "1", "--", sys.executable, "-IBSc",
                                          "import os; print(len(os.sched_getaffinity(0)), os.getenv('OMP_NUM_THREADS'))"])
        self.assertEqual(output, b"1 1\n")
        self.assertEqual(os.sched_getaffinity(0), before)

    def test_matched_windows_reject_mixed_versions_and_crossing_calls(self):
        rows = []
        for arm in ORDER:
            duration = 111000000 if arm == ("default", "bundle") else 100000000
            cases = {key: dict(output=key, audio_s=2, completed=2,
                                trace_ns=[[0, duration], [200000000, 200000000 + duration],
                                          [900000000, 1050000000]])
                     for key in ("single", "batch", "en_es")}
            rows.append(dict(arm=arm, versions={}, settings={}, sdk="1", inputs=[], cases=cases))
        output = reduce_results(rows, 1)
        self.assertFalse(output["fixed"]["single"]["review"])
        self.assertEqual(output["default"]["en_es"]["review"], ["p50_ms", "p95_ms"])
        self.assertEqual(output["fixed"]["batch"]["stats"]["bundle"]["audio_per_second"], 4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            reduce_results(rows[:-1], 1)
        rows[-1]["sdk"] = "2"
        with self.assertRaisesRegex(ValueError, "incomparable"):
            reduce_results(rows, 1)
        rows[-1]["sdk"] = "1"
        rows[-1]["cases"]["single"]["completed"] += 1
        with self.assertRaisesRegex(ValueError, "count"):
            reduce_results(rows, 1)


if __name__ == "__main__":
    unittest.main()
