"""Cross-registration acceptance with synthetic local SDK receipts. No model or device is loaded."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_whisper_bench as fixtures
from core.graph import runtime_key
from models.whisper import registry
from models.whisper.shape import canonical, digest, identity, load
from whisper_eval import model_quality as mq, verify_text


def replace(path, data):
    path.write_bytes(canonical(data))


class Models(unittest.TestCase):
    def setUp(self):
        trial = self.trial = fixtures.Trial()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        self.root = trial.base
        self.out = self.root / "comparison"
        self.serial = 0
        self.args = NS(app=ROOT / "app", baseline=self.arm("1"), candidate=[], references=trial.labels,
                       output=self.out, quality_draws=100, quality_seed=1217, recorded_tools=None,
                       require_intervals=False, source=[])

    def arm(self, key, replies=None, *, tokenizer="a", program="d", **policy):
        self.serial += 1
        root = self.root / f"plan{self.serial}"
        f = self.trial
        f.card["model_id"] = "wsp-" + key * 64
        f.card["files"] = {"model.safetensors": key * 64, "tokenizer.json": tokenizer * 64}
        opts = dict(output=root, expect_id=f.card["model_id"], metric="mixed", cer_languages=["zh"],
                    require_text_verification=True, max_error_percent=40., max_delta_pp=.5)
        f.freeze(**dict(opts, **policy))
        run = f.sdk(self.root / f"trial{self.serial}", replies or [["one two three", "你好"]] * 2)
        m = load(run / "binding/metadata.json")
        p = m["execution_plan"]
        p.update(threads=4, model_id=f.card["model_id"], weights_sha256=key * 64)
        p["graph_key"] = identity({k: v for k, v in p.items() if k != "graph_key"})
        m["runtime"] = dict(code_sha256=program * 64, tokenizers=verify_text.PROFILE["version"])
        m["cache_key"] = runtime_key("whisper", p, m["runtime"])
        actor = dict(load(run / "binding/loaded.json"), cache_key=m["cache_key"])
        done = load(run / "completed.json")
        done["evidence"].update(loaded=actor, graph_key=p["graph_key"], runtime=m["runtime"],
                                weights_sha256=p["weights_sha256"])
        for name, content in (("binding/metadata", m), ("binding/loaded", actor), ("completed", done),
                              ("receipt", dict(load(run / "receipt.json"), completion_sha256=identity(done)))):
            replace(run / (name + ".json"), content)
        return [root, run, self.root / f.card["model_id"]]

    @staticmethod
    def verified(options, plan, arm, finals):
        assert options.verify_text.name == plan["origin"]["model_id"]
        proof = identity([list(x[:2]) if x else None for x in finals.hashes])
        return dict(status="incomplete" if arm["failures"] else "verified",
                    decoder=dict(tokenizer_sha256=plan["origin"]["files"]["tokenizer.json"]),
                    baseline=dict(transcript_sha256=proof), reviewer_sha256="0" * 64, ct2_checked=False)

    def evaluate(self, *candidates):
        self.args.candidate = list(candidates)
        with patch.object(verify_text, "review_arm", side_effect=self.verified):
            return mq.evaluate(self.args)

    def readback(self, index=1):
        path = self.out / f"candidate-{index:03}" / "comparison.json"
        entry = load(self.out / "model-quality.json")["candidates"][index-1]
        self.assertEqual(entry["comparison_sha256"], digest(path))
        return load(path)

    def test_one_baseline_many_candidates_and_token_domains(self):
        result = self.evaluate(self.arm("2"), self.arm("3", [["one", "你们"]] * 2, tokenizer="b"))
        self.assertEqual(result["exit_code"], 2)
        first, second = result["candidates"]
        self.assertEqual(first["relation"], "weights_only")
        self.assertEqual(first["status"], "observed_within_limits")
        self.assertEqual(first["confidence"], "insufficient_evidence")
        self.assertEqual(second["relation"], "model_contract")
        self.assertEqual(second["issues"], ["candidate_quality"])
        self.assertEqual(second["confidence"], "failed")
        self.assertEqual(self.readback()["diagnostics"]["different_tokens"], 0)
        report = self.readback(2)
        self.assertIsNone(report["diagnostics"]["different_tokens"])
        self.assertEqual(report["diagnostics"]["different_text"], 4)
        self.assertFalse(result["hardware_comparison"])
        for output in self.out.rglob("*"):
            if not output.is_file():
                continue
            raw = output.read_text()
            for item in ("one two", "你好", "你们", "u0", str(self.root), "warm_x_ratio", "complete_x_ratio"):
                self.assertNotIn(item, raw)

    def test_partial_delivery_is_not_paired_quality(self):
        result = self.evaluate(self.arm("2", [["one two three", "你好"], [None, "你好"]]))
        row = result["candidates"][0]
        self.assertIn("candidate_delivery", row["issues"])
        self.assertEqual(result["baseline_measured"]["delivered"], 4)
        self.assertEqual(row["measured"], dict(metric="mixed", planned=4, delivered=3, failures={"empty": 1},
                                                error_pct={"overall": None, "en": None, "zh": 0.}, weight_transform=None))
        self.assertEqual(row["confidence"], "failed")
        self.assertIsNone(row["delta_pp"]["overall"])
        report = self.readback()
        self.assertEqual(report["paired_audit"]["status"], "incomplete_pairing")
        self.assertEqual(report["candidate"]["failure_types"], {"empty": 1})
        self.assertEqual(report["diagnostics"]["missing_candidate"], 1)
        subset = report["diagnostics"]["complete_clips_only"]["overall"]
        self.assertEqual((subset["planned_units"], subset["complete_units"]), (5, 2))
        self.assertEqual(subset["delta_pp"], 0.)
        self.assertEqual((subset["base_errors"], subset["test_errors"]), (0, 0))
        self.assertGreater(report["diagnostics"]["qualified_audio"]["baseline_only_s"], 0)
        self.assertFalse((self.out / "candidate-001/paired.csv").exists())

    def test_missing_side_cannot_hide_the_other_sides_ceiling(self):
        self.args.baseline = self.arm("1", [["one", None]] * 2)
        result = self.evaluate(self.arm("2", [[None, "他们"]] * 2))
        cell = result["candidates"][0]
        for side in ("baseline", "candidate"):
            self.assertIn(side + "_delivery", cell["issues"])
            self.assertIn(side + "_quality", cell["issues"])
        report = self.readback()["quality"]
        self.assertEqual(report["baseline_violations"][0]["group"], "en")
        self.assertEqual(report["violations"][0]["group"], "zh")
        self.assertIs(report["passes_frozen_limits"], False)
        self.assertEqual(set(report["delta_pp"].values()), {None})

    def test_failed_reference_arm_and_empty_pair(self):
        self.args.baseline = self.arm("1", [[None, None]] * 2)
        result = self.evaluate(self.arm("2", [[None, None]] * 2))
        self.assertIn("baseline_delivery", result["candidates"][0]["issues"])
        diag = self.readback()["diagnostics"]
        self.assertEqual(diag["missing_both"], 4)
        self.assertIsNone(diag["complete_clips_only"]["overall"]["delta_pp"])

    def test_bad_reference_quality_cannot_be_hidden_by_an_improvement(self):
        self.args.baseline = self.arm("1", [["one", "你们"]] * 2)
        result = self.evaluate(self.arm("2"))
        self.assertEqual(result["candidates"][0]["issues"], ["baseline_quality"])
        self.assertEqual(result["exit_code"], 2)

    def test_strict_intervals_is_distinct_from_a_measured_failure(self):
        self.args.require_intervals = True
        result = self.evaluate(self.arm("1"))
        row = result["candidates"][0]
        self.assertEqual(row["relation"], "same_registration")
        self.assertEqual(row["status"], "observed_within_limits")
        self.assertEqual(row["confidence"], "insufficient_evidence")
        self.assertEqual(result["exit_code"], 3)

    def test_no_quality_budget_is_not_a_pass(self):
        self.args.baseline = self.arm("1", max_error_percent=None, max_delta_pp=None)
        result = self.evaluate(self.arm("2", max_error_percent=None, max_delta_pp=None))
        self.assertEqual(result["exit_code"], 3)
        self.assertEqual(result["candidates"][0]["status"], "unassessed")

    def test_execution_drift_and_duplicate_receipts(self):
        with self.assertRaisesRegex(ValueError, "settings"):
            self.evaluate(self.arm("2", program="e"))
        self.assertFalse((self.out / "model-quality.json").exists())
        self.args.output = self.root / "again"
        target = self.arm("2")
        with self.assertRaisesRegex(ValueError, "receipt reused"):
            self.evaluate(target, target)
        self.assertFalse((self.args.output / "model-quality.json").exists())

    def test_different_ceiling_or_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different recordings"):
            self.evaluate(self.arm("2", max_error_percent=60.))
        self.args.output = self.root / "next"
        self.trial.inputs.reverse()
        fixtures.write_rows(self.trial.manifest, self.trial.inputs)
        with self.assertRaisesRegex(ValueError, "different recordings"):
            self.evaluate(self.arm("3"))

    def histories(self, *, change=False):
        f = self.trial
        opts = dict(cluster_unit="speaker", cluster_namespace="site.v1")
        original = self.root / "prior.jsonl"
        fixtures.write_rows(original, [dict(request_id=f"u{i}", reference="words", cluster=f"old-{i}")
                                       for i in range(2)])
        f.labels.write_bytes(original.read_bytes())
        a = self.arm("1", **opts)[0]
        b = self.arm("2", max_error_percent=45. if change else 40., **opts)[0]
        for i, row in enumerate(f.inputs):
            row["request_id"] = f"new-{i}"
            path = self.root / row["path"]
            path.write_bytes(path.read_bytes()[:-2] + b"\x01\x00")
        fixtures.write_rows(f.manifest, f.inputs)
        fixtures.write_rows(f.labels, [dict(request_id=f"new-{i}", reference=words, cluster=f"now-{i}")
                                       for i, words in enumerate(("one two three", "你好"))])
        self.args.baseline = self.arm("1", exclude_clusters=[(a, original)], **opts)
        candidate = self.arm("2", exclude_clusters=[(b, original)], **opts)
        return candidate, [(a, original), (b, original)]

    def test_recheck_exclusions_without_erasing_different_plan_history(self):
        candidate, prior = self.histories()
        with self.assertRaisesRegex(ValueError, "exclusions"):
            self.evaluate(candidate)
        self.args.prior_plan = prior
        self.args.output = self.out = self.root / "checked"
        self.assertEqual(self.evaluate(candidate)["exit_code"], 0)
        report = self.readback()
        self.assertNotEqual(report["baseline"]["exclusions"], report["candidate"]["exclusions"])
        proofs = load(self.out / "model-quality.json")["sampling"]["verified_prior_designs"]
        self.assertEqual((len(proofs), len(set(proofs.values()))), (2, 1))

    def test_different_prior_policy_or_prior_labels_are_rejected(self):
        candidate, self.args.prior_plan = self.histories(change=True)
        with self.assertRaisesRegex(ValueError, "exclusions"):
            self.evaluate(candidate)
        self.args.prior_plan[0][1].write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "prior labels"):
            mq.PriorPlans(self.args.prior_plan)

    def test_recheck_uses_real_cluster_names_and_original_recordings(self):
        candidate, prior = self.histories()
        direct = mq.PriorPlans(prior)
        plan = load(candidate[0] / "plan.json")
        labels = self.trial.labels
        labels.write_bytes(labels.read_bytes().replace(b"now-0", b"old-0"))
        plan["labels_sha256"] = digest(labels)
        with self.assertRaisesRegex(ValueError, "overlaps on cluster"):
            direct.fingerprint(plan, labels)
        plan["clips"][0]["pcm_sha256"] = load(prior[1][0] / "plan.json")["clips"][0]["pcm_sha256"]
        with self.assertRaisesRegex(ValueError, "overlaps on pcm"):
            direct.fingerprint(plan, labels)

    def test_method_cannot_change_graph_settings_or_host(self):
        baseline = self.args.baseline[1]
        done = load(baseline / "completed.json")
        arm = dict(binding=done["evidence"], invocation=load(baseline / "request.json"))
        key = mq.method(arm, baseline)
        for k, change in (("invocation", {"greedy": {"mode": "graph"}}),
                          ("invocation", {"deployment": "native"}),
                          ("binding", {"device": "npu"}), ("binding", {"arithmetic": "other"})):
            changed = {**arm, k: dict(arm[k], **change)}
            self.assertNotEqual(mq.method(changed, baseline), key)

    def test_refuse_ambiguous_sources_and_mismatched_text(self):
        self.args.source = [["0", "one"], ["0", "two"]]
        with self.assertRaisesRegex(ValueError, "duplicate source"):
            self.evaluate(self.arm("2"))
        self.args.source = []
        with patch.object(verify_text, "review_arm", return_value={"status": "mismatch"}):
            with self.assertRaisesRegex(ValueError, "transcript"):
                mq.evaluate(self.args)
        self.assertFalse((self.out / "model-quality.json").exists())

    def test_local_source_reimport_binds_id_and_digest_then_cleans_up(self):
        origin = load(self.args.baseline[0] / "plan.json")["origin"]
        path = self.root / "model.safetensors"
        path.write_bytes(b"placeholder")
        meta = self.root / "metadata"
        self.out.mkdir()
        call = Mock()
        with patch("models.whisper.registry", NS(register=call)):
            call.return_value = dict(model_id=origin["model_id"], weights_sha256="b" * 64)
            with self.assertRaisesRegex(ValueError, "reproduce"):
                mq.reimport([path, meta], origin, self.out, registered=self.args.baseline[2])
            kw = call.call_args.kwargs
            self.assertEqual(kw["expected_id"], origin["model_id"])
            self.assertEqual(kw["expected"], digest(path))
            self.assertEqual(kw["metadata_root"], meta)
            self.assertEqual(kw["languages"], sorted(origin["prompts"]))
            self.assertFalse(call.call_args.args[1].parent.exists())

    def test_streaming_reimport_never_publishes_or_retries_failed_verification(self):
        origin = load(self.args.baseline[0] / "plan.json")["origin"]
        registered = self.args.baseline[2]
        path = self.root / "model.safetensors"
        path.write_bytes(b"placeholder")
        proof = dict(model_id=origin["model_id"], weights_sha256=origin["files"]["model.safetensors"],
                     registration_verified=True, weights_verified=True, check="source_and_registration",
                     verified_source_sha256=digest(path), published=False)
        with patch.object(registry, "verify_import", create=True, return_value=proof) as call, \
                patch.object(registry, "register") as publish:
            def check():
                return mq.reimport([path], origin, self.out, registered=registered)
            self.assertFalse(check()["temporary_snapshot"])
            self.assertEqual(call.call_args.args, (path, registered.parent))
            self.assertEqual(call.call_args.kwargs["expected_id"], origin["model_id"])
            for key, value in (("registration_verified", False), ("weights_verified", False), ("published", True),
                               ("check", "source_only"), ("verified_source_sha256", None)):
                call.return_value = dict(proof, **{key: value})
                with self.assertRaisesRegex(ValueError, "unverified"):
                    check()
            call.side_effect = FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                check()
            publish.assert_not_called()
            self.assertFalse(self.out.exists())

    def test_isolated_text_check_is_still_required(self):
        self.args.candidate = [self.arm("2")]
        with patch.object(verify_text.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "matching measured tools"):
                mq.evaluate(self.args)
            launch.assert_not_called()

    def test_cli_rejects_missing_arms_and_unsafe_interpreter(self):
        tool = ROOT / "tools/compare_whisper_models.py"
        p = subprocess.run([sys.executable, "-IBS", tool, "--help"], capture_output=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn(b"--candidate", p.stdout)
        p = subprocess.run([sys.executable, "-IBS", tool, "--baseline", "x", "--references", "r",
                            "--candidate", "y", "--output", self.out], capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"expected PLAN", p.stderr)
        p = subprocess.run([sys.executable, "-BS", tool, "--baseline", "x", "--references", "r",
                            "--candidate", "y", "--output", self.out], capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"with -I", p.stderr)
        invalid = self.root / "invalid"
        invalid.mkdir()
        (invalid / "plan.json").write_text('{"private_id":1,"private_id":2}')
        p = subprocess.run([sys.executable, "-IBS", tool, "--baseline", invalid, "r", "m",
                            "--references", "r", "--candidate", "y", "s", "n", "--output", self.out],
                           capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn(b"private_id", p.stderr)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
