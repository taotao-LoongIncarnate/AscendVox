"""CPU-only repetition checks on synthetic text and SDK receipt fixtures."""
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    pos = sys.argv.index("--stage")
    ROOT = Path(sys.argv[pos+1]).resolve(strict=True)
    del sys.argv[pos:pos+2]
sys.path.insert(0, str(ROOT / "tools"))

import audit_whisper_repetition as rt


def observe(ref, out, metric="wer", tokens=8):
    return rt.inspect(rt.norm(ref, metric), rt.norm(out, metric), tokens, 256, metric)


def brute_excess(ref, out):
    """Tiny inputs only. Enumerate all phrases at all positions independently."""
    best = 0
    for start in range(len(out)):
        for size in range(1, 4):
            phrase = out[start:start+size]
            if len(phrase) != size:
                continue
            copies = 0
            while out[start:].startswith(phrase*(copies+1)):
                copies += 1
            if copies < 4:
                continue
            supported = 1
            while phrase*(supported+1) in ref:
                supported += 1
            best = max(best, size*(copies-supported))
    return best


class Detection(unittest.TestCase):
    def test_equivalence_including_legitimate_repeated_speech(self):
        for ref, out, metric in [
            ("One two "*20, "one TWO, "*20, "wer"),
            ("one two three", "ONE, Two! three.", "wer"),
            ("j'ai déjà vu", "J’AI de\u0301ja\u0300 VU", "wer"),
            ("好好学习"*18, "好好学习。"*18, "cer"),
            ("え"*12, "え。"*12, "cer"),
        ]:
            with self.subTest(metric=metric):
                result = observe(ref, out, metric)
                self.assertTrue(result["complete_match"])
                self.assertEqual(result["errors"], 0)
                self.assertFalse(result["review"])
        self.assertTrue(observe("ok "*10, "OK! "*10)["supported_repetition"])

    def test_period_boundaries_and_reference_discount(self):
        self.assertFalse(observe("one", "one "*5)["short_loop"])
        q = observe("one", "one "*6)
        self.assertTrue(q["short_loop"] and q["repeat"] and not q["long_repeat"])
        self.assertFalse(observe("abc def", "abc def "*3)["short_loop"])
        self.assertTrue(observe("abc def", "abc def "*4)["short_loop"])
        self.assertFalse(observe("好", "好"*10, "cer")["short_loop"])
        self.assertTrue(observe("好", "好"*11, "cer")["short_loop"])
        reference = "much better "*8
        self.assertFalse(observe(reference, reference+"much better")["repeat"])
        self.assertTrue(observe(reference, reference+"much better "*4)["repeat"])
        normal = " ".join(str(i) for i in range(200))
        self.assertFalse(observe(normal, normal)["review"])

    def test_independent_loop_enumeration_including_partial_phases(self):
        for ref in ("ab"*4+"a", "ba"*2+"abab", "aaabb"):
            for chars in product("ab", repeat=10):
                out = "".join(chars)
                actual = rt.tandem(ref, out, 3, 1)[0]
                self.assertEqual(actual, brute_excess(ref, out))

    def test_nonadjacent_six_word_recurrence_and_duration_bands(self):
        phrase = "red blue green white black one two three four five six seven "
        value = observe(phrase, phrase+"stop "+phrase+"go "+phrase)
        self.assertTrue(value["long_repeat"] and not value["short_loop"])
        self.assertEqual([rt.duration(x*16000) for x in (5, 6, 15, 16, 25, 26, 30)],
                         ["0_5", "5_15", "5_15", "15_25", "15_25", "25_30", "25_30"])

    def test_long_window_count_and_share(self):
        ref = " ".join(str(i) for i in range(80))
        phrase = " ".join(str(i) for i in range(13))
        repeated = phrase+" stop "+phrase
        self.assertEqual(observe(ref, repeated)["extra_windows"], 8)
        self.assertTrue(observe(ref, repeated)["long_repeat"])
        long = ref+" stop "+phrase
        self.assertEqual(observe(ref, long)["extra_windows"], 8)
        self.assertFalse(observe(ref, long)["long_repeat"])
        self.assertFalse(observe(repeated, repeated)["repeat"])

    def test_budget_and_expansion_are_separate(self):
        r = observe("one", "one two three four five six seven eight nine ten eleven")
        self.assertTrue(r["expansion"] and r["review"] and not r["repeat"])
        self.assertFalse(observe("same", "same", tokens=230)["near_budget"])
        r = observe("same", "same", tokens=231)
        self.assertTrue(r["near_budget"] and r["review"] and not r["repeat"])
        with self.assertRaises(rt.Invalid):
            observe("same", "same", tokens=256)

    def test_mixed_orders_partial_failure_and_recording_denominators(self):
        p = dict(decoding=dict(max_new_tokens=256))
        frozen = [("wer", "0_5", ("hello",)), ("cer", "25_30", ("好",))]
        ok, zh, loop = ("hello", 1, None), ("好", 1, None), ("hello "*12, 12, None)
        failed, bad = (None, None, "no_eos"), (None, None, "other")
        baseline = [[loop, bad], [ok, zh]]
        candidate = [[failed, bad], [ok, zh]]
        totals, orders, bands = rt.summarize(p, frozen, [baseline, candidate])
        self.assertEqual(totals["wer"]["paired"]["baseline_repeat_candidate_failed"], 1)
        self.assertEqual(totals["cer"]["paired"]["both_failed"], 1)
        branch = totals["wer"]["candidate"]
        self.assertEqual((branch["scheduled"], branch["recording_incidence"]["planned"]), (2, 1))
        self.assertIsNone(branch["all_requests_error_percent"])
        self.assertIsNone(branch["equal_recording_error_percent"])
        self.assertEqual(orders[1]["cer"]["candidate"]["all_requests_error_percent"], 0.)
        self.assertEqual(bands["wer"]["0_5"]["candidate"]["failure_counts"], {"no_eos": 1})

    def test_paired_changes_and_amplification(self):
        p = dict(decoding=dict(max_new_tokens=256))
        frozen = [("wer", "0_5", ("hello",))]*5
        ok, small, long = ("hello", 1, None), ("hello "*10, 10, None), ("hello "*36, 36, None)
        a = [[ok, small, small, long, ok]]
        b = [[ok, ok, long, small, small]]
        x = rt.summarize(p, frozen, [a, b])[0]["wer"]["paired"]
        self.assertEqual((x["neither"], x["both"], x["baseline_only"], x["candidate_only"]), (1, 2, 1, 1))
        self.assertEqual((x["amplified"], x["reduced"], x["similar"]), (1, 1, 0))


def save(path, value):
    path.write_bytes(rt.json_bytes(value)+b"\n")


def lines(path, objects):
    path.write_bytes(b"".join(rt.json_bytes(x)+b"\n" for x in objects))


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "fixture"
        self.base.mkdir()
        self.refs = ["private spoken example", "legitimate repeat "*8]
        manifest, labels, clips = [], [], []
        for i, text in enumerate(self.refs):
            n = 16000 if i == 0 else 473600
            raw = bytes([i+1, 0])*n
            wav = self.base / f"unit-{i}.wav"
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 2, 16000, n, "NONE", ""))
                w.writeframes(raw)
            info = dict(request_id=f"private-id-{i}", language="en")
            manifest.append(dict(info, path=wav.name))
            labels.append(dict(info, reference=text))
            clips.append(dict(info, samples=n, pcm_sha256=hashlib.sha256(raw).hexdigest()))
        a = self.a = SimpleNamespace(plan=self.base / "plan.json", manifest=self.base / "m.jsonl",
            labels=self.base / "labels.jsonl", baseline=self.base / "baseline", candidate=self.base / "candidate",
            comparison=self.base / "comparison.json", output=self.root / "result.json")
        lines(a.manifest, manifest)
        lines(a.labels, labels)
        files = {"model.safetensors": "c"*64, "tokenizer.json": "f"*64}
        origin = dict(model_id="synthetic-cpu", eos=500, suppress=[], first=[], vocab=1000, files=files,
                      prompts={"en": [501]}, mels=80)
        ct = dict(model_id=origin["model_id"], source=files, converted=files, mode="registered_ct2")
        p = self.plan = dict(schema=rt.bench.SCHEMA, workload=dict(kind="offline", orders=1, planned=2),
            clips=clips, policy=dict(metric="wer", max_error_percent=12., max_delta_pp=.5, max_clip_percent=15.),
            labels_sha256=rt.digest(a.labels), decoding=rt.bench.options(origin, 1), origin=origin, conversion=ct,
            text_verification=rt.verify_text.PROFILE)
        p["plan_id"] = rt.pin(p)
        save(a.plan, p)
        a.plan_sha256 = rt.digest(a.plan)
        decoder = dict(version=rt.verify_text.PROFILE["version"], module_sha256="7"*64,
                       tokenizer_sha256=files["tokenizer.json"], upstream_tokenizer_sha256=files["tokenizer.json"])
        self.c = dict(plan_id=p["plan_id"], workload=p["workload"], policy=p["policy"], labels_sha256=p["labels_sha256"],
                      text_verification=dict(status="verified", required=True, decoder=decoder,
                                             plan_id=p["plan_id"], reviewer_sha256="d"*64, ct2_checked=True))
        for role in rt.ROLES:
            self.arm(role, self.refs)
        self.bind()

    def bind(self):
        save(self.a.comparison, self.c)
        self.a.comparison_sha256 = rt.digest(self.a.comparison)

    def arm(self, role, outputs, reason="no_eos"):
        p = self.plan
        folder = self.base / role
        folder.mkdir(exist_ok=True)
        cpu = dict(device="cpu", provider="faster-whisper", compute_type="float32", workers=1)
        req = dict(cpu, tool_sha256="a"*64, plan_id=p["plan_id"], run_id=role, deployment="unknown",
                   cpu_threads=1, receipt_schema=rt.RECEIPT_SCHEMA)
        runtime = {"faster-whisper": "synthetic", "ctranslate2": "synthetic", "tokenizers": rt.verify_text.PROFILE["version"]}
        evidence = dict(cpu, model_id=p["origin"]["model_id"], weights_sha256="c"*64, module_sha256="b"*64,
                        devices=[0], route="WhisperModel.ctranslate2", runtime=runtime, conversion_sha256=rt.pin(p["conversion"]))
        rows, proof, fails = [], [], 0
        for i, out in enumerate(outputs):
            row = dict(index=i, api_ns=1, elapsed_ns=2, error=None, input_sha256=rt.pin(p["clips"][i]))
            if out is None:
                row.update(api_ns=None, error=reason)
                proof.append(None)
                fails += 1
            else:
                row.update(text=out, tokens=[i+1])
                proof.append([rt.pin(out), rt.pin(row["tokens"])])
            rows.append(row)
        lines(folder / "order-000.jsonl", rows)
        op = dict(begin_ns=4, finish_ns=10, failed=fails, sha256=rt.digest(folder / "order-000.jsonl"))
        done = dict(orders=[op], started_ns=2, ready_ns=3, stopped_ns=11, evidence=evidence, request_sha256=rt.pin(req))
        receipt = dict(success=not fails, all_delivered=not fails, worker_completed=True, returncode=0, failed=fails,
                       planned=2, start_ns=1, exit_ns=12, completion_sha256=rt.pin(done),
                       request_sha256=rt.pin(req), receipt_schema=req["receipt_schema"])
        for k, r in (("request", req), ("receipt", receipt), ("completed", done)):
            save(folder / (k+".json"), r)
        self.c[role] = rt.review.read_arm(p, folder, [rt.words(ref) for ref in self.refs])[0]
        self.c["text_verification"][role] = dict(matched=2-fails, planned=2, delivery_failures=fails, mismatched=0,
            run_id=role, provider=cpu["provider"], transcript_sha256=rt.pin(proof), tool_sha256=req["tool_sha256"],
            windows=2-fails, mismatched_windows=0, examples=[], source="isolated_sdk", join="verbatim")
        if fails:
            self.c["text_verification"]["status"] = "incomplete"
        if all(k in self.c for k in rt.ROLES):
            self.c["quality"] = rt.review.differences(p, self.c["baseline"], self.c["candidate"])

    def run_cli(self, *extra):
        cmd = [sys.executable, "-IBS", rt.__file__]
        for k, v in vars(self.a).items():
            cmd.extend(["--"+k.replace("_", "-"), str(v)])
        return subprocess.run([*cmd, *extra], capture_output=True, timeout=15)

    def test_clean_readback_has_no_identifying_content(self):
        r = self.run_cli()
        self.assertEqual(r.returncode, 0)
        summary = rt.load(self.a.output)
        self.assertEqual(summary["status"], "no_rule_hit")
        self.assertEqual(summary["by_metric"]["wer"]["baseline"]["matched_repeated"], 1)
        self.assertFalse(summary["production_approved"])
        content = self.a.output.read_bytes()+r.stdout+r.stderr
        for x in (b"private-id", b"private spoken", b"legitimate repeat", b"synthetic-cpu", str(self.root).encode()):
            self.assertNotIn(x, content)
        self.assertEqual(self.run_cli().returncode, 2)
        self.assertEqual(rt.load(self.a.output), summary)

    def test_amplified_long_loop_does_not_override_the_original_verdict(self):
        self.arm("baseline", [self.refs[0], "legitimate repeat "*20])
        self.arm("candidate", [self.refs[0], "legitimate repeat "*35])
        self.bind()
        r = self.run_cli()
        self.assertEqual(r.returncode, 2)
        report = rt.load(self.a.output)
        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["by_duration"]["wer"]["25_30"]["paired"]["amplified"], 1)
        self.assertEqual(report["by_metric"]["wer"]["paired"]["delta_errors_on_repeat"], 30)
        self.assertEqual(report["source_passes_frozen_limits"], self.c["quality"]["passes_frozen_limits"])
        self.assertEqual(rt.load(self.a.comparison), self.c)

    def test_failed_rows_remain_in_both_denominators(self):
        self.arm("candidate", [None, self.refs[1]])
        self.bind()
        r = self.run_cli()
        self.assertEqual(r.returncode, 2)
        self.assertEqual(json.loads(r.stdout)["status"], "review_required")
        c = rt.load(self.a.output)["by_metric"]["wer"]
        self.assertEqual((c["candidate"]["failed"], c["paired"]["not_paired"], c["paired"]["paired"]), (1, 1, 1))
        self.assertIsNone(c["candidate"]["all_requests_error_percent"])

    def test_generic_failures_never_imply_exhaustion(self):
        self.arm("candidate", [None, None], "PrivateFailure")
        self.bind()
        summary = rt.audit(self.a)
        self.assertEqual(summary["by_metric"]["wer"]["candidate"]["failure_counts"], {"other": 2})
        self.assertNotIn(b"PrivateFailure", rt.json_bytes(summary))

    def test_older_text_reports_do_not_gain_new_proofs(self):
        proof = self.c["text_verification"]
        del proof["ct2_checked"]
        for k in rt.ROLES:
            del proof[k]["source"], proof[k]["join"]
        self.bind()
        report = rt.audit(self.a)
        self.assertFalse(report["text_route_recorded"])
        self.assertIsNone(report["ct2_check_recorded"])
        proof["candidate"]["join"] = "verbatim"
        self.bind()
        with self.assertRaisesRegex(rt.Invalid, "incomplete_route"):
            rt.audit(self.a)

    def test_receipt_pins_are_ordered_and_checked_as_a_pair(self):
        pins = [rt.digest(getattr(self.a, k) / "receipt.json") for k in rt.ROLES]
        for attempt in (pins[:1], pins[::-1]):
            result = self.run_cli("--receipt-sha256", *attempt)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(self.a.output.exists())
        self.a.plan = self.a.plan.parent
        self.assertEqual(self.run_cli("--receipt-sha256", *pins).returncode, 0)
        self.assertTrue(rt.load(self.a.output)["receipt_pins_verified"])

    def test_recomputed_anchors_do_not_replace_archive_pins(self):
        self.a.receipt_sha256 = [rt.digest(getattr(self.a, k) / "receipt.json") for k in rt.ROLES]
        # Preserving text, tokens and quality still changes this run's identity.
        self.rewrite(lambda row: row.update(elapsed_ns=3))
        with self.assertRaisesRegex(rt.Invalid, "receipt_pin"):
            rt.audit(self.a)

    def test_a_clean_diagnostic_does_not_qualify_recognition_quality(self):
        self.arm("candidate", ["different words entirely", self.refs[1]])
        self.bind()
        summary = rt.audit(self.a)
        self.assertEqual(summary["status"], "no_rule_hit")
        self.assertFalse(summary["source_passes_frozen_limits"])
        self.assertFalse(summary["production_approved"])

    def test_nonisolated_execution_and_input_directory_writes_are_refused(self):
        result = subprocess.run([sys.executable, "-BS", rt.__file__], capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["issue"], "use_python_3_11_IBS")
        self.a.output = self.a.candidate / "unexpected.json"
        self.assertEqual(self.run_cli().returncode, 2)
        self.assertFalse(self.a.output.exists())

    def rewrite(self, update):
        d = self.a.candidate
        rows = list(rt.records(d / "order-000.jsonl"))
        update(rows[0])
        lines(d / "order-000.jsonl", rows)
        done = rt.load(d / "completed.json")
        done["orders"][0]["sha256"] = rt.digest(d / "order-000.jsonl")
        save(d / "completed.json", done)
        receipt = rt.load(d / "receipt.json")
        receipt["completion_sha256"] = rt.pin(done)
        save(d / "receipt.json", receipt)

    def test_row_rewrite_with_updated_order_hash_still_rejected(self):
        self.rewrite(lambda row: row.update(text="different private content"))
        with self.assertRaisesRegex(rt.Invalid, "text_review_binding"):
            rt.audit(self.a)

    def test_failed_rows_require_the_same_input_pin(self):
        self.arm("candidate", [None, self.refs[1]])
        self.bind()
        self.rewrite(lambda row: row.update(input_sha256="0"*64))
        with self.assertRaisesRegex(rt.Invalid, "row_alignment"):
            rt.audit(self.a)

    def test_input_and_receipt_tampering(self):
        d = self.a.candidate
        for f in (self.a.labels, self.a.plan, self.a.comparison, d / "order-000.jsonl"):
            raw = f.read_bytes()
            f.write_bytes(raw+b" ")
            with self.subTest(name=f.name), self.assertRaises(ValueError):
                rt.audit(self.a)
            f.write_bytes(raw)
        wav = self.base / "unit-0.wav"
        raw = wav.read_bytes()
        wav.write_bytes(raw[:-1]+b"\1")
        with self.assertRaisesRegex(rt.Invalid, "pcm_identity"):
            rt.audit(self.a)
        wav.write_bytes(raw)
        receipt = rt.load(d / "receipt.json")
        receipt["success"] = False
        save(d / "receipt.json", receipt)
        with self.assertRaises(ValueError):
            rt.audit(self.a)

    def test_rebound_proof_and_summary_manipulations(self):
        for field, change in [
                ("text_verification", lambda x: x.update(ct2_checked=False)),
                ("text_verification", lambda x: x["decoder"].update(tokenizer_sha256="0"*64)),
                ("text_verification", lambda x: x["baseline"].update(matched=True)),
                ("candidate", lambda x: x["orders"][0].update(failed=1)),
                ("quality", lambda x: x.update(passes_frozen_limits=None))]:
            snapshot = deepcopy(self.c[field])
            change(self.c[field])
            self.bind()
            with self.subTest(field=field), self.assertRaises(ValueError):
                rt.audit(self.a)
            self.c[field] = snapshot

    def test_duplicate_json_and_extra_order(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}'):
            with self.assertRaises(ValueError):
                rt.parse(raw)
        (self.a.candidate / "order-001.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(rt.Invalid, "order_inventory"):
            rt.audit(self.a)

    def test_missing_or_stale_evidence_has_no_output(self):
        self.a.comparison_sha256 = "0"*64
        for extra in ([], ["--confidential-value"]):
            result = self.run_cli(*extra)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["status"], "invalid_evidence")
            self.assertFalse(self.a.output.exists())
            self.assertNotIn(str(self.root).encode(), result.stdout+result.stderr)
            self.assertNotIn(b"confidential", result.stdout+result.stderr)


if __name__ == "__main__":
    unittest.main()
