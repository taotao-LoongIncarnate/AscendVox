"""No real speech or ballots. CPU contracts for complete, paired acceptance evidence."""
from array import array
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import random
import stat
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import cv2_accept as audit
from tools import cv2_listen as listen
from core.graph import fingerprint


def invoke(*arguments):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            status = audit.main(list(map(str, arguments)))
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


def save(path, data):
    raw = listen.pack(data)
    path.write_bytes(raw)
    return path, listen.digest(raw)


def noise(path, seed):
    rng = random.Random(seed)
    samples = array("h", (rng.randrange(-9000, 9000) for _ in range(12000)))
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())


class SyntheticSpeaker:
    versions = {}

    def read(self, path, generated):
        raw = path.read_bytes()
        return range(8000), listen.digest(raw)

    def __call__(self, sample):
        return [1., 0.]


def simulated(kind, manifest, model):
    # Exercise both real aggregation functions with deliberately trivial scorers.
    if kind == "asr":
        return audit.asr.evaluate(manifest, lambda pcm, lang: "保密" if lang == "zh" else "private text"), {}
    if kind == "speaker":
        return audit.speaker.evaluate(manifest, SyntheticSpeaker()), {}
    rows = [json.loads(v) for v in manifest.read_text().splitlines()]
    groups = []
    for row in rows:
        def summary(side):
            _, x = listen.decode_wave((manifest.parent / row[side]["wav"]).read_bytes(), False)
            offsets = row[side].get("seams", ())
            seams = len(offsets)
            step = max((abs(x[i]-x[i-1])/32768 for i in offsets), default=None)
            return dict(audio_s=.5, seams=seams, seam_clips=int(bool(seams)), contextual_seams=seams,
                        max_clip_fraction=0., quiet_clips=0, constant_clips=0, max_seam_step=step,
                        max_seam_excess_db=2. if seams else None)
        paired = {k: dict(n=1, min=0., max=0., mean=0.) for k in
                  ("duration_delta_pct", "pause_delta_ms", "pitch_shift_st", "contour_mae_st")}
        groups.append(dict(language=row["language"], clips=1, paired=paired, failed_pairs=0, failed_checks={},
                           candidate=summary("candidate"), baseline=summary("baseline")))
    return dict(schema="cv2-prosody-v1", clips=len(groups), groups=groups, thresholds={}, quality_approved=False,
                settings=dict(sample_rate=24000), failed_pairs=0), {}


class Acceptance(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "private-pairs.jsonl"
        self.policy = self.root / "rules.json"
        self.prompt = self.root / "prompt.wav"
        noise(self.prompt, 123)
        gates = dict(pairs=1, min_texts=1, min_raters=2, max_error_rate=.15, max_asr_regression_pp=3.,
                     min_cosine=.5, max_speaker_regression=.1, max_clip_fraction=.01,
                     max_duration_change_pct=10., max_pause_growth_ms=100, min_rating=3.5,
                     max_rating_regression=.2, min_preference=.4, max_issue_rate=.05)
        self.rules = dict(languages={"zh": gates, "en": gates.copy()}, orders=False, capacity=None)
        self.rows = [dict(id=f"private-id-{i}", language=lang, reference=ref, prompt_wav="prompt.wav",
                          listen=dict(voice="secret-speaker"),
                          **{k: dict(wav=f"{k}/{i:06d}.wav") for k in audit.SIDES})
                     for i, (lang, ref) in enumerate((("zh", "保密"), ("en", "private text")))]
        self.plan = self.freeze()
        for n, side in enumerate(audit.SIDES):
            (self.root / side).mkdir()
            for i in range(2):
                noise(self.file(i, side), 10*n+i)

    def file(self, i, side="candidate"):
        return self.root / self.rows[i][side]["wav"]

    def freeze(self):
        self.manifest.write_bytes(b"".join(listen.pack(v)+b"\n" for v in self.rows))
        save(self.policy, self.rules)
        return audit.Study(self.manifest, self.policy).plan

    def study(self):
        return audit.Study(self.manifest, self.policy, self.plan).inspect()

    def evidence(self):
        study = self.study()
        with patch.object(audit, "_run", side_effect=simulated):
            return {k: save(self.root / k, audit.measure(study, k, None if k == "prosody" else self.root))
                    for k in audit.KINDS}

    def panel(self):
        panel = self.root / "listening"
        meta = listen.prepare(self.manifest, panel, 2)
        key = panel / "keeper/key.json"
        obj = json.loads(key.read_bytes())
        ballots = []
        for i, form in enumerate(obj["forms"]):
            answers = [dict(ticket=t["ticket"], preference="tie",
                            **{s: dict(ratings={k: 4 for k in listen.METRICS}, issues=[]) for s in ("A", "B")})
                       for t in form["trials"]]
            ballot = dict(format=listen.BALLOT, study=obj["study"], form=form["id"], rows=answers)
            ballots.append(save(self.root / f"response-{i}", ballot)[0])
        return dict(key=(key, meta["key_sha256"]), ballots=ballots)

    def test_freeze_measure_review_cli_never_releases_or_logs_private_data(self):
        args = [self.manifest, "--policy", self.policy]
        rc, text, _ = invoke("freeze", *args)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(text)["plan_sha256"], self.plan)
        args += ["--expect", self.plan]
        proofs = []
        for kind in audit.KINDS:
            path = self.root / kind
            model = [] if kind == "prosody" else ["--model", self.root]
            with patch.object(audit, "_run", side_effect=simulated):
                rc, out, _ = invoke("measure", kind, *args, *model, "--output", path)
            self.assertEqual(rc, 0)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            proofs.extend(["--"+kind, path, json.loads(out)["sha256"]])
        first = self.root / "no-human"
        self.assertEqual(invoke("review", *args, *proofs, "--output", first)[0], 1)
        self.assertEqual(json.loads(first.read_bytes())["status"], "incomplete")
        panel = self.panel()
        path = self.root / "report"
        command = ["review", *args, *proofs, "--key", *panel["key"], "--ballots", *panel["ballots"],
                   "--output", path]
        rc, out, err = invoke(*command)
        self.assertEqual((rc, err), (0, ""))
        before = path.read_bytes()
        report = json.loads(before)
        self.assertEqual(report["status"], "ready_for_review")
        self.assertFalse(any(report[k] for k in ("quality_approved", "production_approved", "stable_capacity_claimed")))
        self.assertEqual(report["groups"]["en"]["asr"]["metric"], "wer")
        self.assertEqual(report["groups"]["zh"]["listening"]["metrics"]["voice"]["pairs"], 2)
        self.assertEqual(report["groups"]["zh"]["asr"]["units"], 2)
        self.assertEqual(invoke(*command)[0], 2)
        self.assertEqual(path.read_bytes(), before)
        for text in ("private", "保密", str(self.root), "secret-speaker", "000001.wav", "ticket"):
            self.assertNotIn(text, json.dumps(report, ensure_ascii=False)+out+err)

    def test_omitted_pairs_audio_and_duplicate_waveforms_never_become_successes(self):
        proofs = self.evidence()
        self.file(1).unlink()
        report = audit.review(self.study(), evidence=proofs)
        self.assertEqual(report["groups"]["en"]["missing_audio"], {"baseline": 0, "candidate": 1})
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(report["status"], "incomplete")
        self.assertNotIn("bound", report["evidence"].values())
        self.assertRaises(ValueError, audit.measure, self.study(), "prosody")
        self.file(1).write_bytes(self.file(0).read_bytes())
        self.assertRaises(ValueError, self.study)
        self.rows.pop()
        self.assertRaises(ValueError, self.freeze)
        self.rules["languages"].pop("en")
        self.freeze()
        self.assertRaises(ValueError, self.study)

    def test_same_counts_changed_content_unbound_artifacts_and_source_drift(self):
        proofs = self.evidence()
        panel = self.panel()
        noise(self.file(1), 300)
        report = audit.review(self.study(), evidence=proofs)
        self.assertEqual(set(report["evidence"].values()), {"mismatched"})
        self.assertRaises(ValueError, audit.review, self.study(), **panel)
        proofs["asr"] = save(self.root / "old", simulated("asr", self.manifest, None)[0])
        self.assertEqual(audit.review(self.study(), evidence=proofs)["evidence"]["asr"], "unbound")
        proofs["speaker"] = (proofs["speaker"][0], "0"*64)
        self.assertRaises(ValueError, audit.review, self.study(), evidence=proofs)
        noise(self.prompt, 124)
        self.assertRaises(ValueError, self.study)

    def test_mutation_mid_measurement_and_cli_errors_do_not_publish(self):
        def mutate(*args):
            result = simulated(*args)
            noise(self.file(0), 70)
            return result
        out = self.root / "result"
        with patch.object(audit, "_run", side_effect=mutate):
            rc, stdout, stderr = invoke("measure", "prosody", self.manifest, "--policy", self.policy,
                                        "--expect", self.plan, "--output", out)
        self.assertEqual((rc, stdout), (2, ""))
        self.assertNotIn("private", stderr)
        self.assertFalse(out.exists())
        self.assertNotIn("secret", invoke("freeze", "--secret-option")[2])

    def test_policy_and_metadata_constraints(self):
        for patch in (dict(pairs=True), dict(min_raters=0), dict(min_rating=6), dict(max_issue_rate=-.1),
                      dict(typo=2), dict(min_margin=.3)):
            with self.subTest(patch=patch):
                prior = self.rules["languages"]["en"]
                self.rules["languages"]["en"] = dict(prior, **patch)
                self.assertRaises(ValueError, self.freeze)
                self.rules["languages"]["en"] = prior
        for update in (dict(id=self.rows[0]["id"]), dict(unit="char"), dict(candidate=self.rows[0]["candidate"]),
                       dict(candidate=dict(wav="../outside.wav")), dict(reference="***"), dict(language="de"),
                       dict(candidate=dict(wav="candidate/000001.wav", seams=[10, 10]))):
            item = self.rows[1]
            self.rows[1] = dict(item, **update)
            self.assertRaises(ValueError, self.freeze)
            self.rows[1] = item
        self.rules["languages"]["zh"].pop("min_cosine")
        self.assertRaises(ValueError, self.freeze)


    def test_every_language_and_each_report_denominator_is_checked(self):
        proofs = self.evidence()
        file = proofs["asr"][0]
        doc = json.loads(file.read_bytes())
        english = doc["report"]["groups"]["en"]
        english["candidate"].update(errors=1, wer=.5)
        english["regression_pp"] = 50
        proofs["asr"] = save(file, doc)
        result = audit.review(self.study(), evidence=proofs)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["groups"]["en"]["failed"], ["max_asr_regression_pp", "max_error_rate"])
        self.assertEqual(result["groups"]["zh"]["failed"], [])
        for change in (dict(units=1), dict(clips=True), dict(wer=.01), dict(empty_hypotheses=1),
                       dict(audio_s=.7), dict(errors=-1)):
            previous = english["candidate"]
            english["candidate"] = dict(previous, **change)
            proofs["asr"] = save(file, doc)
            self.assertRaises(ValueError, audit.review, self.study(), evidence=proofs)
            english["candidate"] = previous
        doc["report"]["groups"].pop("zh")
        proofs["asr"] = save(file, doc)
        self.assertRaises(ValueError, audit.review, self.study(), evidence=proofs)

    def chinese_proof(self, mode):
        self.rows[0]["reference"] = "繁體"
        self.rules["languages"]["zh"]["asr_normalization"] = mode
        self.plan = self.freeze()
        candidate = audit.asr._pcm(self.file(0))

        def transcribe(pcm, lang):
            if lang == "en":
                return "private text"
            return "繁体" if pcm == candidate else "繁體"

        transcribe.versions = {}
        with patch.object(audit.asr, "LocalWhisper", return_value=transcribe):
            return audit.measure(self.study(), "asr", self.root)

    def test_frozen_chinese_metric_controls_only_the_two_asr_gates(self):
        with patch.object(audit, "_opencc", return_value=lambda s: s.replace("體", "体")) as converter:
            raw = self.chinese_proof("raw")
            converter.assert_not_called()
            dual = self.chinese_proof("raw_with_t2s")
            simplified = self.chinese_proof("t2s")
            self.assertEqual(len({d["plan_sha256"] for d in (raw, dual, simplified)}), 3)
            self.assertEqual(dual["report"], simplified["report"])
            self.assertNotIn("t2s_units", raw["report"]["groups"]["zh"]["candidate"])
            for doc in (raw, dual):
                previous = {"asr": save(self.root / "wrong-plan", doc)}
                self.assertEqual(audit.review(self.study(), evidence=previous)["evidence"]["asr"], "mismatched")
            for mode, document in (("t2s", simplified), ("raw_with_t2s", dual)):
                self.rules["languages"]["zh"]["asr_normalization"] = mode
                self.plan = self.freeze()
                result = audit.review(self.study(), evidence={"asr": save(self.root / "bound", document)})
                group = result["groups"]["zh"]
                self.assertEqual(group["asr"]["scored_as"], "t2s" if mode == "t2s" else "raw")
                self.assertEqual(group["asr"]["raw"]["regression_pp"], 50)
                self.assertEqual(group["asr"]["t2s"]["regression_pp"], 0)
                self.assertEqual(group["asr"]["raw"]["candidate"]["errors"], 1)
                self.assertEqual(group["asr"]["t2s"]["candidate"]["errors"], 0)
                self.assertEqual(group["failed"], [] if mode == "t2s" else ["max_asr_regression_pp", "max_error_rate"])
                self.assertEqual(result["status"], "incomplete" if mode == "t2s" else "rejected")
                self.assertEqual(result["groups"]["en"]["asr"]["metric"], "wer")
                self.assertNotIn("t2s", result["groups"]["en"]["asr"])
                self.assertNotIn("繁", json.dumps([document, result], ensure_ascii=False))

    def test_t2s_is_weighted_over_full_language_and_can_fail_independently(self):
        self.rows[0]["reference"] = "繁體測試"
        self.rows[1].update(language="zh", reference="甲")
        self.rules["languages"].pop("en")
        self.rules["languages"]["zh"].update(pairs=2, asr_normalization="t2s")
        transcripts = {audit.asr._pcm(self.file(i, side)): ref for side, items in (
            ("candidate", ("繁体測試", "乙")), ("baseline", ("繁体測試", "甲"))) for i, ref in enumerate(items)}

        def transcribe(pcm, lang):
            return transcripts[pcm]

        transcribe.versions = {}
        with patch.object(audit, "_opencc", return_value=lambda s: s.replace("體", "体")), \
                patch.object(audit.asr, "LocalWhisper", return_value=transcribe):
            self.plan = self.freeze()
            study = self.study()
            doc = audit.measure(study, "asr", self.root)
        result = audit.review(study, evidence={"asr": save(self.root / "paired", doc)})
        group = result["groups"]["zh"]
        self.assertEqual(group["asr"]["t2s"]["units"], 5)
        self.assertEqual(group["asr"]["t2s"]["candidate"]["rate"], .2)
        self.assertEqual(group["asr"]["t2s"]["regression_pp"], 20)
        self.assertEqual(group["failed"], ["max_asr_regression_pp", "max_error_rate"])
        self.assertEqual(result["status"], "rejected")

    def test_t2s_requires_both_scores_and_independent_denominators(self):
        with patch.object(audit, "_opencc", return_value=lambda s: s.replace("體", "体")):
            proof = json.loads(listen.pack(self.chinese_proof("t2s")))
            study = self.study()
        self.assertEqual(proof["versions"][audit.OPENCC], "0.1.7")
        path = self.root / "asr"

        def invalid(doc):
            self.assertRaises(ValueError, audit.review, study, evidence={"asr": save(path, doc)})

        for side in audit.SIDES:
            for field in ("units", "errors", "cer", "t2s_cer", "t2s_errors", "t2s_units"):
                doc = deepcopy(proof)
                del doc["report"]["groups"]["zh"][side][field]
                invalid(doc)
            for change in (dict(t2s_units=1), dict(t2s_units=True), dict(t2s_cer=.1), dict(t2s_errors=False),
                           dict(t2s_errors=5, t2s_cer=2.5), dict(units=3), dict(errors=2)):
                doc = deepcopy(proof)
                doc["report"]["groups"]["zh"][side].update(change)
                with self.subTest(side=side, change=change):
                    invalid(doc)
        for versions in ({}, {audit.OPENCC: "0.1.6"}):
            invalid(dict(proof, versions=versions))
        doc = deepcopy(proof)
        doc["report"]["groups"]["en"]["baseline"]["t2s_units"] = 2
        invalid(doc)
        doc = deepcopy(proof)
        doc["report"]["groups"]["zh"]["regression_pp"] = 0
        invalid(doc)
        for obj, status in ((proof["report"], "unbound"),
                            (dict(proof, identity=audit._identity("asr", legacy=True)), "mismatched")):
            result = audit.review(study, evidence={"asr": save(path, obj)})
            self.assertEqual(result["evidence"]["asr"], status)
        with patch.object(audit, "_run", return_value=(doc["report"], doc["versions"])), \
                patch.object(audit, "_opencc", return_value=lambda s: s):
            self.assertRaises(ValueError, audit.measure, study, "asr", self.root)

    def test_invalid_modes_missing_or_incompatible_converter_never_fall_back(self):
        for lang, value in (("en", "t2s"), ("en", "raw"), ("zh", False), ("zh", "T2S"), ("zh", None)):
            gate = self.rules["languages"][lang]
            gate["asr_normalization"] = value
            self.assertRaises(ValueError, self.freeze)
            del gate["asr_normalization"]
        self.rules["languages"]["zh"]["asr_normalization"] = "t2s"
        save(self.policy, self.rules)
        with patch("importlib.metadata.distribution", side_effect=ImportError("private")):
            rc, stdout, stderr = invoke("freeze", self.manifest, "--policy", self.policy)
            self.assertEqual((rc, stdout), (2, ""))
            self.assertNotIn("private", stderr)
        with patch("importlib.metadata.distribution") as dist:
            dist.return_value.version = "0.1.6"
            self.assertRaises(ValueError, self.freeze)
            dist.return_value.version = audit.OPENCC_VERSION
            dist.return_value.locate_file.return_value = self.root
            for name in audit.T2S_FILES:
                path = self.root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"untrusted converter")
            self.assertRaises(ValueError, self.freeze)

    def test_preceding_raw_identity_does_not_exempt_other_checks(self):
        proofs = self.evidence()
        for kind, (path, _) in proofs.items():
            doc = json.loads(path.read_bytes())
            doc["identity"] = audit._identity(kind, legacy=True)
            proofs[kind] = save(path, doc)
        self.assertEqual(set(audit.review(self.study(), evidence=proofs)["evidence"].values()), {"bound"})
        path = proofs["asr"][0]
        doc = json.loads(path.read_bytes())
        doc["identity"]["model_sha256"] = "0"*64
        proofs["asr"] = save(path, doc)
        self.assertEqual(audit.review(self.study(), evidence=proofs)["evidence"]["asr"], "mismatched")

    def test_pinned_opencc_if_installed(self):
        from importlib.util import find_spec
        if find_spec("opencc") is None:
            self.skipTest("OpenCC only required for dual Chinese scoring")
        proof = self.chinese_proof("t2s")
        result = audit.review(self.study(), evidence={"asr": save(self.root / "real-opencc", proof)})
        self.assertEqual(result["groups"]["zh"]["asr"]["t2s"]["candidate"]["errors"], 0)
        self.assertEqual(result["groups"]["zh"]["asr"]["raw"]["candidate"]["errors"], 1)
        self.assertEqual(result["groups"]["zh"]["failed"], [])

    def test_seams_and_pitch_require_real_coverage_not_an_available_subset(self):
        self.rules["languages"]["en"].update(max_pitch_shift_st=2., max_seam_step=.7,
                                             max_seam_excess_db=8., min_window_cosine=.4)
        self.plan = self.freeze()
        proof = self.evidence()
        self.rows[1]["candidate"]["seams"] = [6000]
        self.assertEqual(self.freeze(), self.plan)
        self.assertEqual(set(audit.review(self.study(), evidence=proof)["evidence"].values()), {"mismatched"})
        proof = self.evidence()
        path = proof["prosody"][0]
        obj = json.loads(path.read_bytes())
        en = obj["report"]["groups"][1]
        en["paired"]["pitch_shift_st"] = dict(n=0, min=None, max=None, mean=None)
        en["candidate"]["contextual_seams"] = 0
        en["paired"]["pause_delta_ms"] = dict(n=1, min=120., max=120., mean=120.)
        proof["prosody"] = save(path, obj)
        en_result = audit.review(self.study(), evidence=proof)["groups"]["en"]
        self.assertEqual(en_result["failed"], ["max_pause_growth_ms"])
        self.assertTrue({"max_pitch_shift_st", "max_seam_excess_db", "speaker_windows"} <= set(en_result["insufficient"]))
        self.assertNotIn("max_seam_step", en_result["insufficient"])
        for change in [dict(seams=2), dict(max_clip_fraction=.2), dict(max_seam_step=.777)]:
            altered = deepcopy(obj)
            altered["report"]["groups"][1]["candidate"].update(change)
            proof["prosody"] = save(path, altered)
            self.assertRaises(ValueError, audit.review, self.study(), evidence=proof)
        en["paired"]["duration_delta_pct"] = dict(n=1, min=-12., max=-12., mean=-12.)
        proof["prosody"] = save(path, obj)
        self.assertRaises(ValueError, audit.review, self.study(), evidence=proof)
        self.rows[1]["candidate"]["seams"] = [12000]
        self.freeze()
        self.assertRaises(ValueError, self.study)

    def test_unreturned_skipped_and_flagged_ballots(self):
        study, proofs, panel = self.study(), self.evidence(), self.panel()
        votes = panel["ballots"]
        partial = audit.review(study, evidence=proofs, key=panel["key"], ballots=votes[:1])
        self.assertEqual(partial["status"], "incomplete")
        self.assertEqual(partial["groups"]["zh"]["listening"]["missing"], 1)
        self.assertRaises(ValueError, audit.review, study, key=panel["key"], ballots=[votes[0]]*2)
        data = json.loads(votes[0].read_bytes())
        data["rows"][0] = dict(ticket=data["rows"][0]["ticket"], skip=True)
        for side in ("A", "B"):
            data["rows"][1][side]["issues"] = ["omission"]
            data["rows"][1][side]["ratings"]["emotion"] = 1
        save(votes[0], data)
        result = audit.review(study, evidence=proofs, **panel)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(sum(s["listening"]["skipped"] for s in result["groups"].values()), 1)
        self.assertEqual({k for s in result["groups"].values() for k in s["failed"]},
                         {"max_issue_rate_omission", "min_rating_emotion"})

    def test_order_failures_not_erased_by_leftover_wavs_or_eos_recovery(self):
        self.rules["orders"] = True
        self.plan = self.freeze()
        study = self.study()
        records = [dict(index=i, ok=True, file=f"{i:06d}.wav", frames=12000, attempts=1, eos_failures=0,
                        error=None) for i in range(2)]
        order = dict(schema="tts-offline-v1", scheduled=2, completed=2, failed=0, eos_retries=1, recovered=0, audio_s=1.,
                     attempts=2, eos_failures=0, errors={}, quality_approved=False, sample_rate=24000, rows=records)
        files = {"baseline": save(self.root / "base.json", order)}
        self.assertIn("candidate_order", audit.review(study, orders=files)["groups"]["en"]["insufficient"])
        self.assertRaises(ValueError, audit.review, study, orders=dict(files, candidate=files["baseline"]))
        records[0].update(attempts=2, eos_failures=1)
        records[1].update(ok=False, file=None, frames=0, error="TimeoutError")
        order.update(attempts=3, eos_failures=1, recovered=1, failed=1, completed=1,
                     errors={"TimeoutError": 1}, audio_s=.5)
        files["candidate"] = save(self.root / "new.json", order)
        result = audit.review(study, orders=files)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["orders"]["candidate"]["recovered"], 1)
        self.assertEqual(result["groups"]["en"]["failed"], ["candidate_order"])
        records[0]["frames"] -= 1
        files["candidate"] = save(self.root / "new.json", order)
        self.assertRaises(ValueError, audit.review, study, orders=files)

    def test_capacity_is_separate_and_cached_claims_do_not_count(self):
        # Reuse deterministic trial timelines only. Never start the loopback server.
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            from test_cv2_capacity import plan, simulate
        finally:
            sys.path.pop(0)
        c = audit.capacity
        p = plan()
        bad = simulate(p, bad="error")
        payload = dict(schema=c.SCHEMA, policy=c.DEFAULTS, conditions=p,
                       measurements=[simulate(p), bad], hourly_cost=12.)
        record = dict(payload, digest=fingerprint(payload), quality_approved=False, stable_capacity_claimed=False,
                      assessment={"highest_contiguous_candidate": 100}, comparison=None)
        path = self.root / "capacity"
        self.rules["capacity"] = dict(mode="open_rps", fixture_sha256=p["fixture_sha256"],
                                      workload_sha256=p["workload_sha256"], min_level=1., limits={})
        self.plan = self.freeze()
        study = self.study()
        self.assertEqual(audit.review(study)["capacity_blocker"], "incomplete")
        result = audit.review(study, capacity_report=save(path, record))
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["capacity"]["highest_contiguous_candidate"])
        self.assertFalse(result["capacity"]["paired_with_audio"])
        record["measurements"].pop()
        self.assertRaises(ValueError, audit.review, study, capacity_report=save(path, record))

    def test_invalid_files_and_internal_links(self):
        self.file(1).unlink()
        self.file(1).symlink_to(self.file(0))
        self.assertRaises((OSError, ValueError), self.study)
        self.file(1).unlink()
        self.file(1).hardlink_to(self.file(0))
        self.assertRaises((OSError, ValueError), self.study)
        self.file(1).unlink()
        self.file(1).write_bytes(self.file(0).read_bytes()[:-1])
        self.assertRaises(ValueError, self.study)

    def test_actual_asr_and_speaker_paths_with_synthetic_feature_extractors(self):
        class Reader:
            versions = {}

            def __call__(self, pcm, lang):
                return "保密" if lang == "zh" else ""

        study = self.study()
        with patch.object(audit.asr, "LocalWhisper", return_value=Reader()), \
                patch.object(audit.speaker, "WeSpeaker", return_value=SyntheticSpeaker()):
            evidence = {k: save(self.root / k, audit.measure(study, k, self.prompt)) for k in ("asr", "speaker")}
        result = audit.review(study, evidence=evidence)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("empty_asr_candidate", result["groups"]["en"]["failed"])
        self.assertEqual(result["groups"]["en"]["speaker"]["candidate"]["min_cosine"], 1.)

    def test_actual_prosody_if_installed(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy only needed to generate new prosody evidence")
        self.rows[1].update(language="zh", reference="第二项")
        self.rules["languages"].pop("en")
        self.rules["languages"]["zh"].update(pairs=2, min_texts=2, max_seam_step=.8)
        self.plan = self.freeze()
        for i, row in enumerate(self.rows):
            row["candidate"]["seams"] = [500+i, 9000+i]
        self.freeze()
        with wave.open(str(self.file(1)), "rb") as wav:
            data = wav.readframes(12000)
        with wave.open(str(self.file(1)), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes(data + data[:7778])
        study = self.study()
        obj = audit.measure(study, "prosody")
        result = audit.review(study, evidence={"prosody": save(self.root / "real-prosody", obj)})
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["evidence"]["prosody"], "bound")
        self.assertEqual(result["groups"]["zh"]["prosody"]["duration_delta_pct"]["pairs"], 2)
        self.assertEqual(result["groups"]["zh"]["prosody"]["seams"], 4)
        self.assertIn("max_duration_change_pct", result["groups"]["zh"]["failed"])


if __name__ == "__main__":
    unittest.main()
