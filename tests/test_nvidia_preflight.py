"""Private preparation tests. No accelerator, package installation, external services or real prices."""
from pathlib import Path
import base64
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests"), str(ROOT / "app"), str(ROOT)]
import nvidia_preflight as prep
import nvidia_stack as stack
import test_whisper_bench as bench
from whisper_eval import plan, sweep


class Prepare(unittest.TestCase):
    def setUp(self):
        self.case = bench.Trial()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.folder = self.case.base
        self.ct = self.folder / "private-local-name"
        self.n = 0

    def command(self, task, *args, rc=0):
        self.n += 1
        out = self.folder / f"out-{self.n}"
        cmd = [sys.executable, "-IBS", str(ROOT / "tools/nvidia_preflight.py"), task,
               *map(str, args), "--output", str(out)]
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, rc, result.stderr[:200])
        self.assertFalse(result.stderr)
        self.assertNotIn(str(self.folder).encode(), result.stdout)
        self.assertNotIn(b"private-local-name", result.stdout)
        reply = json.loads(result.stdout)
        self.assertEqual(reply, plan.load(out / "summary.json"))
        self.assertEqual(reply["exit_code"], rc)
        self.assertFalse(reply["model_executed"] or reply["production_approved"] or reply["device_ownership_verified"])
        self.assertFalse((out / "summary.json").stat().st_mode & 0o077)
        return reply, out

    def freeze(self, **kwargs):
        model = self.ct / "model"
        model.mkdir(parents=True)
        for name in plan.CT_FILES:
            (model / name).write_bytes(name.encode())
        pins = plan.ct_pins(model)
        spec = self.case.card
        for key in ("tokenizer.json", "preprocessor_config.json"):
            spec["files"][key] = pins[key]
        plan.emit(self.ct / "lineage.json", dict(schema=plan.SCHEMA, model_id=spec["model_id"],
                  storage="float16", source=spec["files"], converted=pins, tensors_checked=12))
        options = dict(corpus="held-out", max_error_percent=12, ascend_padding="faster_whisper", converted=self.ct)
        with patch("whisper_eval.plan.check_tensors", return_value=(12, None)):
            self.case.freeze(**dict(options, **kwargs))
        self.args = ["--plan", self.case.args.output, "--expect-id", self.case.plan["plan_id"],
                     "--manifest", self.case.manifest, "--converted", self.ct]

    def test_pinned_plan_checks_pcm_and_conversion_even_without_labels_on_the_gpu_host(self):
        self.freeze()
        self.case.labels.unlink()
        reply, _ = self.command("plan", *self.args)
        self.assertEqual(reply["status"], "plan_checked")
        self.assertEqual(reply["inputs"], 2)
        self.assertFalse(reply["labels_checked"] or reply["conversion_tensors_checked"])
        wrong, _ = self.command("plan", *self.args[:3], "1"*64, *self.args[4:], rc=1)
        self.assertEqual(wrong["phase"], "plan_identity")
        wav = self.folder / "clip0.wav"
        original = wav.read_bytes()
        wav.write_bytes(original[:-1] + b"1")
        changed, _ = self.command("plan", *self.args, rc=1)
        self.assertEqual(changed["phase"], "ordered_pcm")
        wav.write_bytes(original)
        (self.ct / "model/model.bin").write_bytes(b"changed")
        corrupt, _ = self.command("plan", *self.args, rc=1)
        self.assertEqual(corrupt["phase"], "ct2_artifacts")

    def test_development_is_not_a_held_out_trial(self):
        self.freeze(corpus="development")
        reply, _ = self.command("plan", *self.args, rc=1)
        self.assertEqual(reply["phase"], "paired_policy")
        self.assertNotIn("study_id", reply)

    def test_complete_grid_recomputed_not_replaced_by_a_single_online_plan(self):
        self.freeze(lanes=2, seconds=1800, seed=7, orders=None)
        self.command("plan", *self.args, rc=1)
        folder = self.folder / "grid"
        grid = sweep.build(NS(plan=self.case.args.output, output=folder, lanes=[2, 4], seeds=[7, 9]))
        args = ["--sweep", folder, "--expect-id", grid["sweep_id"], *self.args[4:]]
        reply, _ = self.command("plan", *args)
        self.assertEqual(reply["cells"], 4)
        self.assertEqual(len(reply["client_sha256"]), 64)
        file = folder / "n004-s9/plan.json"
        body = plan.load(file)
        body["workload"]["schedule_sha256"] = "0"*64
        file.write_bytes(plan.canonical(body))
        self.command("plan", *args, rc=1)

    def test_summary_only_is_never_a_paired_audit(self):
        self.freeze()
        fake = self.folder / "private-local-name-record"
        fake.mkdir()
        plan.emit(fake / "summary.json", dict(status="checked", production_approved=True))
        report, out = self.command("review", *self.args, "--baseline", fake, "--candidate", fake,
                                   "--registered", fake, "--references", self.case.labels, rc=1)
        self.assertEqual(report["phase"], "paired_receipts")
        self.assertNotIn("comparison_sha256", report)
        self.assertFalse((out / "paired").exists())

    def test_wheel_inventory_checks_metadata_and_every_payload_digest(self):
        parent = self.folder / "wheelhouse"
        parent.mkdir()
        packages = stack.pins()
        self.assertEqual(len(packages), 22)
        def create(path, stem, key, version, corrupt=False):
            entries = {stem + ".dist-info/METADATA": f"Name: {key}\nVersion: {version}\n\n".encode(),
                       stem + ".dist-info/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
                       "placeholder.dat": b"synthetic input"}
            record = stem + ".dist-info/RECORD"
            lines = []
            with zipfile.ZipFile(path, "w") as wheel:
                for f, data in entries.items():
                    h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
                    lines.append(f"{f},sha256={h},{len(data)}\n")
                    wheel.writestr(f, b"synthetic error" if corrupt and f == "placeholder.dat" else data)
                wheel.writestr(record, "".join(lines) + f"{record},,\n")
        for name, version in packages.items():
            base = name.replace("-", "_") + "-" + version
            path = parent / (base + "-py3-none-any.whl")
            create(path, base, name, version)
        reply, out = self.command("wheels", "--wheels", parent)
        self.assertEqual(reply["lock_sha256"], plan.digest(out / "requirements.lock"))
        self.assertEqual(reply["inventory_sha256"], plan.digest(out / "SHA256SUMS"))
        self.assertFalse(reply["trusted_source_verified"] or reply["dependencies_verified"])
        self.assertIn(f"{name}=={version} --hash=sha256:{plan.digest(path)}", (out / "requirements.lock").read_text())
        duplicate = path.with_name(base + "-cp312-cp312-manylinux_2_17_x86_64.whl")
        duplicate.write_bytes(path.read_bytes())
        self.command("wheels", "--wheels", parent, rc=1)
        duplicate.unlink()
        moved = path.with_name(base + "-cp312-cp312-linux_aarch64.whl")
        path.rename(moved)
        self.command("wheels", "--wheels", parent, rc=1)
        moved.unlink()
        self.command("wheels", "--wheels", parent, rc=1)
        create(path, base, name, version, corrupt=True)
        self.command("wheels", "--wheels", parent, rc=1)
        create(path, base, "other", "0")
        self.command("wheels", "--wheels", parent, rc=1)
        path.unlink()
        path.symlink_to(out / "requirements.lock")
        self.command("wheels", "--wheels", parent, rc=1)

    def test_installed_record_must_match_exact_file(self):
        path = self.folder / "test_module.py"
        path.write_bytes(b"one")
        pin = hashlib.sha256(path.read_bytes())
        row = NS(size=3, hash=NS(mode="sha256", value=base64.urlsafe_b64encode(pin.digest()).rstrip(b"=").decode()))
        package = NS(locate_file=lambda f: path)
        self.assertEqual(stack.installed_file(package, row), pin.hexdigest())
        path.write_bytes(b"two")
        with self.assertRaisesRegex(stack.Invalid, "installed_file_differs"):
            stack.installed_file(package, row)
        row.hash = None
        with self.assertRaisesRegex(stack.Invalid, "missing_or_unpinned"):
            stack.installed_file(package, row)

    def test_no_driver_call_without_explicit_opt_in_and_no_promotion_of_failed_inventory(self):
        args = NS(app=ROOT / "app", timeout_s=20, compute_type=None, cuda=False)
        record = dict(ok=False, code="missing_package", components=["ctranslate2"])
        with patch("nvidia_preflight.subprocess.run") as child:
            child.return_value = NS(returncode=2, stdout=plan.canonical(record))
            report = prep.inventory(args)
            self.assertEqual(child.call_args.args[0][-1], "")
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["cuda_inventory_checked"])
            args.cuda = True
            self.assertFalse(prep.inventory(args)["cuda_inventory_checked"])
            self.assertEqual(child.call_args.args[0][-1], "float16")
            child.return_value = NS(returncode=0, stdout=plan.canonical(dict(ok=True, data=dict(status="ready"))))
            with self.assertRaises(ValueError):
                prep.inventory(args)
            child.return_value = NS(returncode=2, stdout=plan.canonical(dict(record, code="private-local-name")))
            with self.assertRaises(ValueError):
                prep.inventory(args)
        with patch("nvidia_stack.ctypes.CDLL", side_effect=OSError("private-local-name")):
            with self.assertRaisesRegex(stack.Invalid, "^cuda_libraries_unavailable$"):
                stack.libraries()

    def test_price_record_binds_evidence_and_never_accepts_unfilled_or_extra_fields(self):
        file = self.folder / "terms.json"
        args = NS(prices=file, prices_sha256=None, price_evidence=None, host_economics=True)
        initial = plan.load(ROOT / "deployment/nvidia/price-template.json")
        def check(record):
            file.write_bytes(plan.canonical(record))
            args.prices_sha256 = plan.digest(file)
            return prep.prices(args)
        with self.assertRaises((TypeError, ValueError)):
            check(initial)
        sample = dict(initial, currency="USD", date_utc="2026-01-01")
        for name in prep.ARMS:
            sample[name] = dict(initial[name], deployment="native", hourly_rate=1.25,
                                minimum_billing_s=0, billing_quantum_s=1)
        self.assertEqual(check(sample), sample)
        for invalid in (dict(sample, currency="usd"), dict(sample, private="private-local-name"),
                        dict(sample, date_utc="2026-13-36"), dict(sample, source="invoice"),
                        *(dict(sample, baseline=dict(sample["baseline"], **change)) for change in
                          (dict(hourly_rate=True), dict(hourly_rate=0), dict(billing_quantum_s=0),
                           dict(deployment="unknown"), dict(device="npu"), dict(minimum_billing_s=-1)))):
            with self.assertRaises((TypeError, ValueError)):
                check(invalid)
        args.price_evidence = [self.folder / f"quote-{idx}" for idx in (1, 2)]
        with self.assertRaises(ValueError):
            check(sample)
        sample["source"] = "quote"
        for key, path in zip(prep.ARMS, args.price_evidence):
            path.write_bytes(key.encode())
            sample[key]["evidence_sha256"] = plan.digest(path)
        self.assertEqual(check(sample), sample)
        file.write_bytes(file.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            prep.prices(args)
        args.price_evidence.reverse()
        with self.assertRaises(ValueError):
            check(sample)


if __name__ == "__main__":
    unittest.main(verbosity=2)
